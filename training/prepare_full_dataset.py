
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import json
import re



PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "hf_cache"

PROCESSED_DIR = DATA_DIR / "processed" / "full"

IMAGE_DIR = PROCESSED_DIR / "images"

for folder in [
    CACHE_DIR,
    IMAGE_DIR / "train",
    IMAGE_DIR / "dev",
    IMAGE_DIR / "test"
]:
    folder.mkdir(parents=True, exist_ok=True)




print("Loading Flickr8k dataset...")

dataset = load_dataset(
    "intro/flickr8k",
    cache_dir=str(CACHE_DIR)
)

print("\nDataset loaded successfully!")




def clean_caption(caption):

    caption = caption.lower()

    caption = re.sub(
        r"[^a-z0-9\s]",
        "",
        caption
    )

    caption = re.sub(
        r"\s+",
        " ",
        caption
    ).strip()

    caption = "startseq " + caption + " endseq"

    return caption



for split_name in ["train", "dev", "test"]:

    print(f"\nProcessing {split_name} split...")

    split_data = dataset[split_name]

    processed_records = []

    for index, sample in enumerate(split_data):

        
        image = sample["image"].convert("RGB")

        
        image = image.resize(
            (224, 224),
            Image.Resampling.LANCZOS
        )

        
        image_name = f"{split_name}_{index:05d}.jpg"

        image_path = IMAGE_DIR / split_name / image_name

       
        image.save(
            image_path,
            format="JPEG",
            quality=95
        )

       
        captions = []

        for i in range(5):

            original_caption = sample[f"caption_{i}"]

            cleaned = clean_caption(original_caption)

            captions.append(cleaned)

        
        record = {
            "image_id": image_name,
            "image_path": f"images/{split_name}/{image_name}",
            "captions": captions
        }

        processed_records.append(record)

        if (index + 1) % 500 == 0:

            print(
                f"Processed {index + 1}/{len(split_data)} images"
            )

    
    json_path = PROCESSED_DIR / f"{split_name}.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            processed_records,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\n{split_name} processing completed!")
    print("Images:", len(processed_records))
    print("Caption count:", len(processed_records) * 5)
    print("JSON saved:", json_path)



print("\n========== DATASET SUMMARY ==========")

for split_name in ["train", "dev", "test"]:

    json_path = PROCESSED_DIR / f"{split_name}.json"

    with open(json_path, "r", encoding="utf-8") as file:

        records = json.load(file)

    print(
        f"{split_name}: "
        f"{len(records)} images, "
        f"{len(records) * 5} captions"
    )

print("\nFULL DATASET PREPROCESSING COMPLETED!")
