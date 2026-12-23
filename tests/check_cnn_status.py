
import torch
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_caption_model import ImageCaptionModel

VOCAB_SIZE = 7634

model = ImageCaptionModel(vocab_size=VOCAB_SIZE)

checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_model.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nCNN PARAMETER STATUS")

trainable = 0
frozen = 0

for name, parameter in model.encoder.named_parameters():

    if parameter.requires_grad:
        trainable += parameter.numel()
    else:
        frozen += parameter.numel()

print("Trainable CNN parameters:", trainable)
print("Frozen CNN parameters:", frozen)

print("\nLSTM PARAMETER STATUS")

decoder_trainable = sum(
    parameter.numel()
    for parameter in model.decoder.parameters()
    if parameter.requires_grad
)

print("Trainable LSTM parameters:", decoder_trainable)

print("\nCNN STATUS CHECK COMPLETED!")
