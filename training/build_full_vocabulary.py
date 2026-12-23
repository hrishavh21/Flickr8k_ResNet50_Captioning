
from pathlib import Path
from collections import Counter
import json




PROJECT_ROOT = Path(__file__).resolve().parents[1]

FULL_DIR = PROJECT_ROOT / "data" / "processed" / "full"

TRAIN_FILE = FULL_DIR / "train.json"
DEV_FILE = FULL_DIR / "dev.json"
TEST_FILE = FULL_DIR / "test.json"

VOCAB_FILE = FULL_DIR / "vocabulary.json"

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

MIN_FREQUENCY = 1


print("=" * 60)
print("FULL DATASET VOCABULARY BUILDING")
print("=" * 60)



with open(TRAIN_FILE, "r", encoding="utf-8") as file:
    train_data = json.load(file)

print("\nTraining images:", len(train_data))




word_counter = Counter()

for item in train_data:

    for caption in item["captions"]:

        words = caption.split()

        word_counter.update(words)


print("Total training captions:", len(train_data) * 5)

print(
    "Unique words before filtering:",
    len(word_counter)
)



vocabulary = [PAD_TOKEN, UNK_TOKEN]

for word, frequency in sorted(word_counter.items()):

    if frequency >= MIN_FREQUENCY:

        vocabulary.append(word)


word_to_index = {
    word: index
    for index, word in enumerate(vocabulary)
}

index_to_word = {
    str(index): word
    for word, index in word_to_index.items()
}


print("\nVocabulary size:", len(vocabulary))




vocab_data = {
    "word_to_index": word_to_index,
    "index_to_word": index_to_word,
    "vocabulary_size": len(vocabulary),
    "minimum_frequency": MIN_FREQUENCY
}

with open(VOCAB_FILE, "w", encoding="utf-8") as file:

    json.dump(
        vocab_data,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\nVocabulary saved:", VOCAB_FILE)



def tokenize_split(split_name, json_file):

    print(f"\nTokenizing {split_name} split...")

    with open(json_file, "r", encoding="utf-8") as file:

        image_data = json.load(file)

    tokenized_captions = []

    for item in image_data:

        for caption in item["captions"]:

            words = caption.split()

            token_ids = [
                word_to_index.get(
                    word,
                    word_to_index[UNK_TOKEN]
                )
                for word in words
            ]

            tokenized_captions.append({

                "image": item["image_path"],

                "image_id": item["image_id"],

                "caption": caption,

                "tokens": token_ids,

                "length": len(token_ids)

            })

    output_file = FULL_DIR / f"{split_name}_tokenized.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            tokenized_captions,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Images:", len(image_data))

    print("Caption records:", len(tokenized_captions))

    print("Saved:", output_file)

    return tokenized_captions




train_tokenized = tokenize_split("train", TRAIN_FILE)

dev_tokenized = tokenize_split("dev", DEV_FILE)

test_tokenized = tokenize_split("test", TEST_FILE)



print("\n" + "=" * 60)
print("TOKENIZATION EXAMPLE")
print("=" * 60)

example = train_tokenized[0]

print("\nOriginal caption:")

print(example["caption"])

print("\nNumerical tokens:")

print(example["tokens"])

print("\nCaption length:")

print(example["length"])



print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("Vocabulary size:", len(vocabulary))

print("Training caption records:", len(train_tokenized))

print("Validation caption records:", len(dev_tokenized))

print("Testing caption records:", len(test_tokenized))

print("\nFULL VOCABULARY BUILDING COMPLETED!")
