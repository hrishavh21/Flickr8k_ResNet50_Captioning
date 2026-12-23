
import torch
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "models"))

from image_caption_model_finetune import ImageCaptionModel

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

with open(FULL_DIR / "vocabulary.json", "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = len(vocabulary["word_to_index"])

model = ImageCaptionModel(vocab_size=vocab_size)

print("\nCNN PARAMETER STATUS")

trainable_cnn = 0
frozen_cnn = 0

for name, parameter in model.encoder.cnn.named_parameters():

    if parameter.requires_grad:
        trainable_cnn += parameter.numel()
    else:
        frozen_cnn += parameter.numel()

print("Trainable CNN parameters:", trainable_cnn)
print("Frozen CNN parameters:", frozen_cnn)

print("\nLSTM PARAMETER STATUS")

trainable_lstm = sum(
    parameter.numel()
    for parameter in model.decoder.parameters()
    if parameter.requires_grad
)

print("Trainable LSTM parameters:", trainable_lstm)

print("\nTRAINABLE CNN LAYERS")

for name, parameter in model.encoder.cnn.named_parameters():

    if parameter.requires_grad:
        print(name)

print("\nFINE-TUNING STATUS CHECK COMPLETED!")
