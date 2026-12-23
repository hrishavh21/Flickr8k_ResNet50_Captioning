
from pathlib import Path
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "hf_cache"

DATASET_ID = "intro/flickr8k"

print("=" * 60)
print("FLICKR8K DATASET EXPLORATION")
print("=" * 60)


dataset = load_dataset(
    DATASET_ID,
    cache_dir=str(CACHE_DIR)
)


print("\n1. DATASET SPLITS")

for split_name, split_data in dataset.items():
    print(f"{split_name}: {len(split_data)} images")


print("\n2. DATASET STRUCTURE")

for split_name, split_data in dataset.items():
    print(f"\nSplit: {split_name}")
    print("Columns:", split_data.column_names)
    print("Features:", split_data.features)


print("\n3. CAPTION ANALYSIS")

for split_name, split_data in dataset.items():

    caption_columns = [
        col for col in split_data.column_names
        if col.startswith("caption_")
    ]

    print(f"\nSplit: {split_name}")
    print("Caption columns:", caption_columns)

    if not caption_columns:
        print("No caption_ columns found.")
        continue

    missing_captions = 0

    for row in split_data:
        for col in caption_columns:
            caption = row[col]

            if caption is None or not str(caption).strip():
                missing_captions += 1

    print("Captions per image:", len(caption_columns))
    print("Total caption entries:", len(split_data) * len(caption_columns))
    print("Missing captions:", missing_captions)


print("\n4. IMAGE DIMENSIONS")

train_data = dataset["train"]

for index in range(min(5, len(train_data))):
    sample = train_data[index]
    image = sample["image"]

    if image is not None:
        print(
            f"Image {index + 1}: "
            f"Width={image.width}, Height={image.height}, "
            f"Mode={image.mode}"
        )
    else:
        print(f"Image {index + 1}: Missing image")


print("\n5. SAMPLE IMAGE CAPTIONS")

sample = train_data[0]

for index, col in enumerate(
    [c for c in train_data.column_names if c.startswith("caption_")],
    start=1
):
    print(f"Caption {index}: {sample[col]}")

print("\n" + "=" * 60)
print("DATASET EXPLORATION COMPLETED!")
print("=" * 60)
