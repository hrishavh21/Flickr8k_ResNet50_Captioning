
from pathlib import Path
import re
import json

from datasets import load_dataset
from PIL import Image
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
PROCESSED_DIR = DATA_DIR / "processed"

IMAGE_DIR = PROCESSED_DIR / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "intro/flickr8k"


image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def clean_caption(caption):

    caption = caption.lower()

    
    caption = re.sub(r"[^a-z0-9\s]", "", caption)

  
    caption = re.sub(r"\s+", " ", caption).strip()

    
    caption = "startseq " + caption + " endseq"

    return caption


print("Loading Flickr8k dataset...")

dataset = load_dataset(
    DATASET_ID,
    cache_dir=str(CACHE_DIR)
)


sample_count = min(100, len(dataset["train"]))

processed_captions = []

print("\nStarting preprocessing...")

for index in range(sample_count):

    sample = dataset["train"][index]

    
    image = sample["image"].convert("RGB")

    image_tensor = image_transform(image)

    
    image_path = IMAGE_DIR / f"image_{index}.jpg"

    resized_image = image.resize((224, 224))
    resized_image.save(image_path, format="JPEG")

    
    for caption_index in range(5):

        column_name = f"caption_{caption_index}"

        if column_name not in sample:
            continue

        cleaned = clean_caption(sample[column_name])

        processed_captions.append({
            "image": f"image_{index}.jpg",
            "caption": cleaned
        })

    if (index + 1) % 10 == 0:
        print(f"Processed {index + 1}/{sample_count} images")


captions_path = PROCESSED_DIR / "captions.json"

with open(captions_path, "w", encoding="utf-8") as file:
    json.dump(
        processed_captions,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nPreprocessing completed!")
print("Images saved:", sample_count)
print("Captions saved:", len(processed_captions))
print("Image folder:", IMAGE_DIR)
print("Caption file:", captions_path)


if processed_captions:
    print("\nExample cleaned caption:")
    print(processed_captions[0]["caption"])
