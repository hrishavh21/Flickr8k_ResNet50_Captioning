
from pathlib import Path
import json
import torch

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms
from PIL import Image

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "models"))

from image_caption_model import ImageCaptionModel



PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGE_DIR = PROCESSED_DIR / "images"

CAPTIONS_FILE = PROCESSED_DIR / "tokenized_captions.json"
VOCAB_FILE = PROCESSED_DIR / "vocabulary.json"



device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)



with open(VOCAB_FILE, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = vocabulary["vocabulary_size"]

print("Vocabulary size:", vocab_size)



transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



class ImageCaptionDataset(Dataset):

    def __init__(self):

        with open(CAPTIONS_FILE, "r", encoding="utf-8") as file:
            self.data = json.load(file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        image = Image.open(
            IMAGE_DIR / item["image"]
        ).convert("RGB")

        image = transform(image)

        caption = torch.tensor(
            item["tokens"],
            dtype=torch.long
        )

        return image, caption



def collate_fn(batch):

    images, captions = zip(*batch)

    images = torch.stack(images)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0
    )

    return images, captions



dataset = ImageCaptionDataset()

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)



print("\nInitializing CNN + LSTM model...")

model = ImageCaptionModel(
    vocab_size=vocab_size
).to(device)

model.eval()



images, captions = next(iter(dataloader))

images = images.to(device)
captions = captions.to(device)



with torch.no_grad():

    predictions = model(images, captions)



print("\nCOMPLETE MODEL INFORMATION")

print("Input images:", images.shape)
print("Input captions:", captions.shape)
print("Prediction output:", predictions.shape)

print("Device:", predictions.device)

print("\nCNN + LSTM MODEL TEST COMPLETED!")
