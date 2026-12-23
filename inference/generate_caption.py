
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms



PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_model.pth"
VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "full" / "vocabulary.json"

sys.path.insert(0, str(PROJECT_ROOT))

from models.image_caption_model import ImageCaptionModel




DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LENGTH = 30
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
START_TOKEN = "startseq"
END_TOKEN = "endseq"



transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])





def load_vocabulary():

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

   
    word_to_id = data["word_to_index"]

   
    word_to_id = {
        word: int(index)
        for word, index in word_to_id.items()
    }

   
    id_to_word = {
        index: word
        for word, index in word_to_id.items()
    }

    print("Vocabulary loaded successfully!")

    return word_to_id, id_to_word





def load_model(vocab_size):

    model = ImageCaptionModel(
        vocab_size=vocab_size
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Trained model loaded successfully!")

    return model




def generate_caption(model, image_path, word_to_id, id_to_word):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

   
    with torch.no_grad():

        features = model.encoder(image_tensor)

       
        hidden = torch.tanh(
            model.decoder.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            model.decoder.feature_to_cell(features)
        ).unsqueeze(0)
 
      
        current_word = word_to_id[START_TOKEN]

        generated_words = []

        for _ in range(MAX_LENGTH):

            input_token = torch.tensor(
                [[current_word]],
                dtype=torch.long,
                device=DEVICE
            )

           
            embedding = model.decoder.embedding(input_token)

           
            output, (hidden, cell) = model.decoder.lstm(
                embedding,
                (hidden, cell)
            )

            
            scores = model.decoder.fc(output.squeeze(1))

           
            predicted_id = scores.argmax(dim=1).item()

            predicted_word = id_to_word.get(
                predicted_id,
                UNK_TOKEN
            )

           
            if predicted_word == END_TOKEN:
                break

            if predicted_word not in [PAD_TOKEN, START_TOKEN]:
                generated_words.append(predicted_word)

            current_word = predicted_id

    caption = " ".join(generated_words)

    return caption




def main():

    parser = argparse.ArgumentParser(
        description="Generate a caption for an image"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {VOCAB_PATH}"
        )

    print("Using device:", DEVICE)

    word_to_id, id_to_word = load_vocabulary()

    print("Vocabulary size:", len(word_to_id))

    model = load_model(len(word_to_id))

    caption = generate_caption(
        model,
        image_path,
        word_to_id,
        id_to_word
    )

    print("\n" + "=" * 50)
    print("GENERATED CAPTION:")
    print(caption)
    print("=" * 50)


if __name__ == "__main__":
    main()
