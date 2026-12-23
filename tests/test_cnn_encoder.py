
from pathlib import Path
import json

import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms, models



PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGE_DIR = PROCESSED_DIR / "images"

CAPTIONS_FILE = PROCESSED_DIR / "tokenized_captions.json"

BATCH_SIZE = 8
NUM_WORKERS = 0



device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))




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

        return image, torch.tensor(
            item["tokens"],
            dtype=torch.long
        )




dataset = ImageCaptionDataset(
    CAPTIONS_FILE,
    IMAGE_DIR,
    image_transform
)


def collate_fn(batch):

    images, captions = zip(*batch)

   
    images = torch.stack(images, dim=0)

   
    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0
    )

    return images, captions



dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn
)

print("\nTotal samples:", len(dataset))




print("\nLoading pretrained ResNet50...")

resnet = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)


cnn_encoder = nn.Sequential(
    *list(resnet.children())[:-1]
)


for parameter in cnn_encoder.parameters():
    parameter.requires_grad = False


cnn_encoder = cnn_encoder.to(device)

cnn_encoder.eval()

print("ResNet50 loaded successfully!")




images, captions = next(iter(dataloader))


images = images.to(device)

print("\nInput image shape:", images.shape)

with torch.inference_mode():

    features = cnn_encoder(images)

   
    features = features.squeeze(-1).squeeze(-1)

print("\nCNN FEATURE INFORMATION")

print("Feature shape:", features.shape)
print("Feature type:", features.dtype)
print("Feature device:", features.device)




print("\n" + "=" * 55)
print("CNN ENCODER TEST COMPLETED!")
print("=" * 55)
