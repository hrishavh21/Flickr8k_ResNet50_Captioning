
from pathlib import Path
import sys
import json

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
from torchvision import transforms



PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

from models.image_caption_model import ImageCaptionModel



BATCH_SIZE = 8

LEARNING_RATE = 0.0001

MAX_TRAIN_BATCHES = 100
MAX_VAL_BATCHES = 25

PAD_ID = 0

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))



VOCAB_FILE = FULL_DIR / "vocabulary.json"

with open(VOCAB_FILE, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = vocabulary["vocabulary_size"]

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
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
    collate_fn=collate_fn
)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
    collate_fn=collate_fn
)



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

print("Model initialized successfully!")




def train_one_epoch():

    model.train()

   
    model.encoder.eval()

    total_loss = 0.0
    processed_batches = 0

    for batch_index, (images, captions) in enumerate(train_loader):

        if batch_index >= MAX_TRAIN_BATCHES:
            break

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

        
        optimizer.step()

        total_loss += loss.item()

        processed_batches += 1

        if (batch_index + 1) % 20 == 0:

            print(
                f"Training batch "
                f"{batch_index + 1}/{MAX_TRAIN_BATCHES} "
                f"| Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / processed_batches

    return average_loss




def validate_one_epoch():

    model.eval()

    total_loss = 0.0
    processed_batches = 0

    with torch.no_grad():

        for batch_index, (images, captions) in enumerate(dev_loader):

            if batch_index >= MAX_VAL_BATCHES:
                break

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

            processed_batches += 1

    average_loss = total_loss / processed_batches

    return average_loss




print("\nStarting training pipeline test...")

train_loss = train_one_epoch()

print("\nTraining test completed!")

print("Average training loss:", round(train_loss, 4))




print("\nStarting validation test...")

val_loss = validate_one_epoch()

print("Average validation loss:", round(val_loss, 4))




checkpoint_path = CHECKPOINT_DIR / "training_pipeline_test.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab_size": vocab_size,
        "train_loss": train_loss,
        "val_loss": val_loss
    },
    checkpoint_path
)

print("\nCheckpoint saved at:", checkpoint_path)

print("\nTRAINING PIPELINE TEST COMPLETED!")
