
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_JSON = PROJECT_ROOT / "data" / "processed" / "full" / "test.json"

IMAGE_ID = "test_00677.jpg"

with open(TEST_JSON, "r", encoding="utf-8") as file:
    data = json.load(file)

print("\nSearching for:", IMAGE_ID)

for item in data:

    image_name = Path(item["image_path"]).name

    if image_name == IMAGE_ID:

        print("\nIMAGE FOUND!")
        print("Image:", image_name)

        print("\nREFERENCE CAPTIONS:")

        captions = item.get("captions", [])

        for number, caption in enumerate(captions, start=1):
            print(f"{number}. {caption}")

        break

else:
    print("Image not found. Please check the JSON structure.")
