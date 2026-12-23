
from pathlib import Path
import sys
import json
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
from torchvision import transforms




PROJECT_ROOT = Path(__file__).resolve().parents[1]

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = CHECKPOINT_DIR / "training_history.json"

sys.path.insert(0, str(PROJECT_ROOT))

from models.image_caption_model import ImageCaptionModel




BATCH_SIZE = 8

EPOCHS = 15

LEARNING_RATE = 0.0001

PAD_ID = 0

PATIENCE = 3

NUM_WORKERS = 0

SEED = 42




random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)




device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)

print("CNN + LSTM IMAGE CAPTIONING TRAINING")

print("=" * 60)

print("\nUsing device:", device)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))




VOCAB_FILE = FULL_DIR / "vocabulary.json"

with open(VOCAB_FILE, "r", encoding="utf-8") as file:

    vocabulary = json.load(file)

vocab_size = vocabulary["vocabulary_size"]

print("\nVocabulary size:", vocab_size)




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

        image = Image.open(image_path).convert("RGB")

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
        padding_value=PAD_ID
    )

    return images, captions




print("\nLoading datasets...")

train_dataset = Flickr8kDataset(
    FULL_DIR / "train_tokenized.json"
)

dev_dataset = Flickr8kDataset(
    FULL_DIR / "dev_tokenized.json"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    collate_fn=collate_fn
)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    collate_fn=collate_fn
)

print("Training samples:", len(train_dataset))

print("Validation samples:", len(dev_dataset))

print("Training batches:", len(train_loader))

print("Validation batches:", len(dev_loader))




print("\nInitializing CNN + LSTM model...")

model = ImageCaptionModel(
    vocab_size=vocab_size
).to(device)

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)

optimizer = torch.optim.AdamW(
    model.decoder.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)

print("Model initialized successfully!")




def train_one_epoch(epoch):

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

       
        outputs = model(images, captions)

       
        targets = captions[:, 1:]

        loss = criterion(
            outputs.reshape(-1, vocab_size),
            targets.reshape(-1)
        )

        
        loss.backward()

        
        torch.nn.utils.clip_grad_norm_(
            model.decoder.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item()

        if (batch_index + 1) % 100 == 0:

            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Batch [{batch_index + 1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / len(train_loader)

    return average_loss




def validate_one_epoch():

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

            outputs = model(images, captions)

            targets = captions[:, 1:]

            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            total_loss += loss.item()

    average_loss = total_loss / len(dev_loader)

    return average_loss




history = {
    "train_loss": [],
    "validation_loss": []
}

best_val_loss = float("inf")

epochs_without_improvement = 0




print("\nStarting full model training...")

print("=" * 60)

for epoch in range(1, EPOCHS + 1):

    print(f"\nStarting Epoch {epoch}/{EPOCHS}")

    train_loss = train_one_epoch(epoch)

    val_loss = validate_one_epoch()

    current_lr = optimizer.param_groups[0]["lr"]

    print("\nEpoch Results")

    print("Training Loss:", round(train_loss, 4))

    print("Validation Loss:", round(val_loss, 4))

    print("Learning Rate:", current_lr)

    history["train_loss"].append(train_loss)

    history["validation_loss"].append(val_loss)

    
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(history, file, indent=4)

    
    scheduler.step(val_loss)

    
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        epochs_without_improvement = 0

        checkpoint_path = (
            CHECKPOINT_DIR / "best_model.pth"
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "vocab_size": vocab_size
            },
            checkpoint_path
        )

        print("\nBest model saved!")

    else:

        epochs_without_improvement += 1

        print(
            "\nNo validation improvement:",
            epochs_without_improvement
        )

    print("=" * 60)

   
    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated!")

        break



print("\nTRAINING COMPLETED!")

print("Best validation loss:", round(best_val_loss, 4))

print(
    "Best model:",
    CHECKPOINT_DIR / "best_model.pth"
)

print("Training history:", HISTORY_FILE)

print("\nCNN + LSTM TRAINING FINISHED!")
