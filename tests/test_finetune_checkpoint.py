
import torch
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT / "models"))

from image_caption_model_finetune import ImageCaptionModel

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pth"

VOCAB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full"
    / "vocabulary.json"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = len(vocabulary["word_to_index"])

print("Using device:", device)
print("Vocabulary size:", vocab_size)


model = ImageCaptionModel(vocab_size=vocab_size)


checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)


model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(device)

print("\nCHECKPOINT LOADED SUCCESSFULLY!")

print("Previous epoch:", checkpoint["epoch"])
print("Previous best validation loss:", checkpoint["best_val_loss"])


print("\nCNN TRAINABILITY")

for name, parameter in model.encoder.cnn.named_parameters():

    if parameter.requires_grad:
        print(name, "-> TRAINABLE")

print("\nCHECKPOINT COMPATIBILITY TEST PASSED!")
