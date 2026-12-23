
import json
import sys
import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_caption_model import ImageCaptionModel
from models.image_caption_model_finetune import (
    ImageCaptionModel as FineTunedModel
)

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

VOCAB_PATH = FULL_DIR / "vocabulary.json"

ORIGINAL_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
FINETUNED_CHECKPOINT = CHECKPOINT_DIR / "best_model_finetuned.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 30



with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocab_data = json.load(file)

word_to_id = vocab_data["word_to_index"]

id_to_word = {
    int(index): word
    for word, index in word_to_id.items()
}



transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


original_model = ImageCaptionModel(
    vocab_size=len(word_to_id)
)

finetuned_model = FineTunedModel(
    vocab_size=len(word_to_id)
)

original_data = torch.load(
    ORIGINAL_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

finetuned_data = torch.load(
    FINETUNED_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

original_model.load_state_dict(
    original_data["model_state_dict"]
)

finetuned_model.load_state_dict(
    finetuned_data["model_state_dict"]
)

original_model.to(DEVICE).eval()
finetuned_model.to(DEVICE).eval()

print("Both models loaded successfully!")


def generate_caption(model, image):

    with torch.no_grad():

        image = image.unsqueeze(0).to(DEVICE)

        features = model.encoder(image)

        hidden = torch.tanh(
            model.decoder.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            model.decoder.feature_to_cell(features)
        ).unsqueeze(0)

        current_word = word_to_id["startseq"]

        generated = []

        for _ in range(MAX_LENGTH):

            token = torch.tensor(
                [[current_word]],
                dtype=torch.long,
                device=DEVICE
            )

            embedding = model.decoder.embedding(token)

            output, (hidden, cell) = model.decoder.lstm(
                embedding,
                (hidden, cell)
            )

            scores = model.decoder.fc(output.squeeze(1))

            predicted_id = scores.argmax(dim=1).item()

            word = id_to_word.get(
                predicted_id,
                "<unk>"
            )

            if word == "endseq":
                break

            if word not in ["<pad>", "startseq"]:
                generated.append(word)

            current_word = predicted_id

    return " ".join(generated)




with open(
    FULL_DIR / "test.json",
    "r",
    encoding="utf-8"
) as file:
    test_data = json.load(file)

random.seed(42)

selected_images = random.sample(
    test_data,
    min(10, len(test_data))
)



print("\n" + "=" * 70)
print("ORIGINAL CNN + LSTM VS FINE-TUNED CNN + LSTM")
print("=" * 70)

for index, item in enumerate(selected_images, start=1):

    image_name = Path(item["image_path"]).name

    image_path = FULL_DIR / item["image_path"]

    if not image_path.exists():
        image_path = FULL_DIR / "images" / "test" / image_name

    if not image_path.exists():
        print("Image not found:", image_name)
        continue

    with Image.open(image_path) as img:
        image = transform(img.convert("RGB"))

    original_caption = generate_caption(
        original_model,
        image
    )

    finetuned_caption = generate_caption(
        finetuned_model,
        image
    )

    print(f"\nIMAGE {index}: {image_name}")

    print("Original model :", original_caption)

    print("Fine-tuned model:", finetuned_caption)

    print("\nREFERENCE CAPTIONS:")

    for caption in item["captions"]:
        print("-", caption.replace("startseq", "").replace("endseq", "").strip())

    print("-" * 70)
