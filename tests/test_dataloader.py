
from pathlib import Path
import json

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.nn.utils.rnn import pad_sequence



PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGE_DIR = PROCESSED_DIR / "images"

CAPTIONS_FILE = PROCESSED_DIR / "tokenized_captions.json"
VOCAB_FILE = PROCESSED_DIR / "vocabulary.json"



BATCH_SIZE = 16
NUM_WORKERS = 0  



image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



class ImageCaptionDataset(Dataset):

    def __init__(self, captions_file, image_dir, transform=None):

        with open(captions_file, "r", encoding="utf-8") as file:
            self.data = json.load(file)

        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        
        image_path = self.image_dir / item["image"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

       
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



dataset = ImageCaptionDataset(
    captions_file=CAPTIONS_FILE,
    image_dir=IMAGE_DIR,
    transform=image_transform
)



dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn
)



print("=" * 60)
print("PYTORCH DATASET AND DATALOADER")
print("=" * 60)

print("\nTotal image-caption pairs:", len(dataset))
print("Batch size:", BATCH_SIZE)
print("Total batches:", len(dataloader))

images, captions = next(iter(dataloader))

print("\nBATCH INFORMATION")

print("Images shape:", images.shape)
print("Captions shape:", captions.shape)

print("\nIMAGE INFORMATION")
print("Image tensor type:", images.dtype)
print("Image tensor device:", images.device)

print("\nCAPTION INFORMATION")
print("Caption tensor type:", captions.dtype)
print("First caption tokens:", captions[0].tolist())

print("\n" + "=" * 60)
print("DATALOADER TEST COMPLETED!")
print("=" * 60)
