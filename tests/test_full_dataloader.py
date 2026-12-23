
from pathlib import Path
import json

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
from torchvision import transforms




PROJECT_ROOT = Path(__file__).resolve().parents[1]

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

TRAIN_FILE = FULL_DIR / "train_tokenized.json"
DEV_FILE = FULL_DIR / "dev_tokenized.json"
TEST_FILE = FULL_DIR / "test_tokenized.json"




device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))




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
        padding_value=0
    )

    return images, captions




train_dataset = Flickr8kDataset(TRAIN_FILE)

dev_dataset = Flickr8kDataset(DEV_FILE)

test_dataset = Flickr8kDataset(TEST_FILE)


print("\nDATASET INFORMATION")

print("Training samples:", len(train_dataset))

print("Validation samples:", len(dev_dataset))

print("Testing samples:", len(test_dataset))



BATCH_SIZE = 8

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

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
    collate_fn=collate_fn
)



print("\nTESTING TRAINING DATALOADER")

images, captions = next(iter(train_loader))


print("\nIMAGE INFORMATION")

print("Image batch shape:", images.shape)

print("Image data type:", images.dtype)

print("Image device:", images.device)


print("\nCAPTION INFORMATION")

print("Caption batch shape:", captions.shape)

print("Caption data type:", captions.dtype)

print("Caption device:", captions.device)


print("\nFIRST CAPTION TOKENS")

print(captions[0].tolist())


print("\nBATCH INFORMATION")

print("Batch size:", images.size(0))

print("Number of training batches:", len(train_loader))

print("Number of validation batches:", len(dev_loader))

print("Number of testing batches:", len(test_loader))


print("\nFULL DATALOADER TEST COMPLETED!")
