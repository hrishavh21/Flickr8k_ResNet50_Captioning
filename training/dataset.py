import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

PAD_ID = 0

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
            image = image_transform(img.convert("RGB"))

        caption = torch.tensor(item["tokens"], dtype=torch.long)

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