
from pathlib import Path
import json

import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms, models

from lstm_decoder import LSTMDecoder



PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGE_DIR = PROCESSED_DIR / "images"

CAPTIONS_FILE = PROCESSED_DIR / "tokenized_captions.json"
VOCAB_FILE = PROCESSED_DIR / "vocabulary.json"



BATCH_SIZE = 4
EMBEDDING_SIZE = 256
HIDDEN_SIZE = 512
FEATURE_SIZE = 2048



device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)



with open(VOCAB_FILE, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

VOCAB_SIZE = vocabulary["vocabulary_size"]

print("Vocabulary size:", VOCAB_SIZE)



image_transform = transforms.Compose([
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

        image = image_transform(image)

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
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)



print("\nLoading ResNet50...")

resnet = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

cnn_encoder = nn.Sequential(
    *list(resnet.children())[:-1]
)

cnn_encoder = cnn_encoder.to(device)
cnn_encoder.eval()

for parameter in cnn_encoder.parameters():
    parameter.requires_grad = False



print("\nInitializing LSTM Decoder...")

decoder = LSTMDecoder(
    feature_size=FEATURE_SIZE,
    embedding_size=EMBEDDING_SIZE,
    hidden_size=HIDDEN_SIZE,
    vocab_size=VOCAB_SIZE
)

decoder = decoder.to(device)



images, captions = next(iter(dataloader))

images = images.to(device)
captions = captions.to(device)



with torch.no_grad():
    features = cnn_encoder(images)

    features = features.squeeze(-1).squeeze(-1)



logits = decoder(features, captions)



print("\nCNN INFORMATION")
print("Image shape:", images.shape)
print("Feature shape:", features.shape)

print("\nLSTM INFORMATION")
print("Caption input shape:", captions.shape)
print("Decoder output shape:", logits.shape)

print("\nDevice:", logits.device)

print("\nLSTM DECODER TEST COMPLETED!")
