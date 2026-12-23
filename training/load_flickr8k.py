



from pathlib import Path
from datasets import load_dataset
import matplotlib.pyplot as plt




PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

CACHE_DIR = DATA_DIR / "hf_cache"

PROCESSED_DIR = DATA_DIR / "processed"




CACHE_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)




DATASET_ID = "intro/flickr8k"




print("Downloading Flickr8k dataset...")

dataset = load_dataset(
    DATASET_ID,
    cache_dir=str(CACHE_DIR)
)

print("\nDataset downloaded successfully!")




print("\nDataset Information:")
print(dataset)




print("\nNumber of images:")

for split_name, split_data in dataset.items():

    print(split_name, ":", len(split_data), "images")




sample = dataset["train"][0]




image = sample["image"].convert("RGB")

print("\nImage Information:")
print("Image size:", image.size)




captions = [
    sample[f"caption_{i}"]
    for i in range(5)
]


print("\nFive captions of the selected image:")

for index, caption in enumerate(captions, start=1):

    print(f"Caption {index}: {caption}")




plt.figure(figsize=(8, 6))

plt.imshow(image)

plt.title("Flickr8k Sample Image")

plt.axis("off")




preview_path = PROCESSED_DIR / "sample_preview.png"

plt.savefig(
    preview_path,
    bbox_inches="tight"
)

print("\nSample preview saved at:", preview_path)




plt.show()


print("\nPhase 2 - Step 1 completed!")
