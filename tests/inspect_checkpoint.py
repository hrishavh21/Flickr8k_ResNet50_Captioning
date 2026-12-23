
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pth"

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

print("\nCHECKPOINT INFORMATION")

if isinstance(checkpoint, dict):
    print("Top-level keys:", list(checkpoint.keys()))

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    print("\nMODEL PARAMETERS")
    for key in list(state_dict.keys())[:15]:
        print(key)

    print("\nTotal parameter tensors:", len(state_dict))
else:
    print("Checkpoint type:", type(checkpoint))

print("\nCHECKPOINT INSPECTION COMPLETED!")
