
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms
from PIL import Image
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

BASELINE_PATH = CHECKPOINT_DIR / "best_model.pth"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model_finetuned.pth"

TRAIN_JSON = FULL_DIR / "train_tokenized.json"
DEV_JSON = FULL_DIR / "dev_tokenized.json"
VOCAB_JSON = FULL_DIR / "vocabulary.json"

sys.path.append(str(PROJECT_ROOT / "models"))

from image_caption_model_finetune import ImageCaptionModel



BATCH_SIZE = 4
EPOCHS = 5

CNN_LR = 1e-5
LSTM_LR = 1e-4

PATIENCE = 2
NUM_WORKERS = 0

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))



with open(VOCAB_JSON, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = len(vocabulary["word_to_index"])

print("Vocabulary size:", vocab_size)



image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class Flickr8kDataset(Dataset):

    def __init__(self, json_file):

        with open(json_file, "r", encoding="utf-8") as file:
            self.data = json.load(file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        image_path = FULL_DIR / item["image"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")
            image = image_transform(image)

        caption = torch.tensor(
            item["tokens"],
            dtype=torch.long
        )

        return image, caption


def collate_fn(batch):

    images, captions = zip(*batch)

    images = torch.stack(images, dim=0)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0
    )

    return images, captions




train_dataset = Flickr8kDataset(TRAIN_JSON)
dev_dataset = Flickr8kDataset(DEV_JSON)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda"),
    collate_fn=collate_fn
)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda"),
    collate_fn=collate_fn
)

print("\nDATASET INFORMATION")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(dev_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(dev_loader))



model = ImageCaptionModel(
    vocab_size=vocab_size
)

checkpoint = torch.load(
    BASELINE_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(device)

print("\nBASELINE CHECKPOINT LOADED")
print("Starting from epoch:", checkpoint["epoch"])
print("Previous best validation loss:", checkpoint["best_val_loss"])



optimizer = torch.optim.AdamW(
    [
        {
            "params": model.encoder.cnn[7].parameters(),
            "lr": CNN_LR
        },
        {
            "params": model.decoder.parameters(),
            "lr": LSTM_LR
        }
    ],
    weight_decay=1e-4
)

criterion = nn.CrossEntropyLoss(
    ignore_index=0
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(device.type == "cuda")
)



def train_one_epoch():

    model.train()

   
    model.encoder.eval()

    total_loss = 0.0

    for batch_index, (images, captions) in enumerate(train_loader):

        images = images.to(
            device,
            non_blocking=True
        )

        captions = captions.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):

            outputs = model(images, captions)

            targets = captions[:, 1:]

            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            [
                p for p in model.parameters()
                if p.requires_grad
            ],
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if (batch_index + 1) % 500 == 0:
            print(
                f"Batch [{batch_index + 1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / len(train_loader)



def validate():

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for images, captions in dev_loader:

            images = images.to(
                device,
                non_blocking=True
            )

            captions = captions.to(
                device,
                non_blocking=True
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):

                outputs = model(images, captions)

                targets = captions[:, 1:]

                loss = criterion(
                    outputs.reshape(-1, vocab_size),
                    targets.reshape(-1)
                )

            total_loss += loss.item()

    return total_loss / len(dev_loader)



best_val_loss = float("inf")
epochs_without_improvement = 0

print("\nSTARTING RESNET50 + LSTM FINE-TUNING")

for epoch in range(EPOCHS):

    print("\n" + "=" * 55)
    print(f"EPOCH [{epoch + 1}/{EPOCHS}]")
    print("=" * 55)

    train_loss = train_one_epoch()

    val_loss = validate()

    print(f"\nTraining Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")

    print(
        f"CNN Learning Rate: "
        f"{optimizer.param_groups[0]['lr']}"
    )

    print(
        f"LSTM Learning Rate: "
        f"{optimizer.param_groups[1]['lr']}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "vocab_size": vocab_size
            },
            BEST_MODEL_PATH
        )

        print("\nBEST FINE-TUNED MODEL SAVED!")

    else:

        epochs_without_improvement += 1

        print(
            "\nNo validation improvement:",
            epochs_without_improvement
        )

    if epochs_without_improvement >= PATIENCE:

        print("\nEARLY STOPPING ACTIVATED!")
        break

print("\n" + "=" * 55)
print("FINE-TUNING COMPLETED!")
print("Best validation loss:", best_val_loss)
print("Saved model:", BEST_MODEL_PATH)
print("=" * 55)
