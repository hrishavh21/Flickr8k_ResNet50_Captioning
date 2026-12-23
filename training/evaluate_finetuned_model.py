
import json
import sys
from pathlib import Path

import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_caption_model_finetune import ImageCaptionModel
from training.test_full_dataloader import Flickr8kDataset


FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "best_model_finetuned.pth"
)

VOCAB_PATH = FULL_DIR / "vocabulary.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 30

print("Using device:", DEVICE)



with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocab_data = json.load(file)

word_to_id = vocab_data["word_to_index"]

id_to_word = {
    int(index): word
    for word, index in word_to_id.items()
}

print("Vocabulary size:", len(word_to_id))



test_dataset = Flickr8kDataset(
    FULL_DIR / "test_tokenized.json"
)

print("Test caption records:", len(test_dataset))



model = ImageCaptionModel(
    vocab_size=len(word_to_id)
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(DEVICE)
model.eval()

print("\nFINE-TUNED CHECKPOINT LOADED")
print("Best epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["best_val_loss"])


def generate_caption(image):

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

    return generated




with open(
    FULL_DIR / "test.json",
    "r",
    encoding="utf-8"
) as file:

    original_data = json.load(file)


reference_map = {}

for item in original_data:

    image_name = Path(item["image_path"]).name

    reference_map[image_name] = [
        caption.replace("startseq", "")
               .replace("endseq", "")
               .strip()
               .split()
        for caption in item["captions"]
    ]




unique_indices = {}

for index, item in enumerate(test_dataset.data):

    image_name = Path(item["image"]).name

    if image_name not in unique_indices:
        unique_indices[image_name] = index




references = []
hypotheses = []

smooth = SmoothingFunction().method1

print("\nStarting fine-tuned model evaluation...")

print(
    "Unique test images:",
    len(unique_indices)
)

for count, (image_name, index) in enumerate(
    unique_indices.items(),
    start=1
):

    image, _ = test_dataset[index]

    prediction = generate_caption(image)

    hypotheses.append(prediction)
    references.append(reference_map[image_name])

    if count % 100 == 0:

        print(
            f"Processed {count}/{len(unique_indices)} images"
        )




bleu1 = corpus_bleu(
    references,
    hypotheses,
    weights=(1, 0, 0, 0),
    smoothing_function=smooth
)

bleu4 = corpus_bleu(
    references,
    hypotheses,
    weights=(0.25, 0.25, 0.25, 0.25),
    smoothing_function=smooth
)



print("\n========== FINE-TUNED TEST RESULTS ==========")

print(f"BLEU-1: {bleu1:.4f}")
print(f"BLEU-4: {bleu4:.4f}")

print(
    "Test images evaluated:",
    len(hypotheses)
)

print("=============================================")
