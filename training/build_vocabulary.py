
from pathlib import Path
from collections import Counter
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CAPTIONS_FILE = PROCESSED_DIR / "captions.json"

VOCAB_FILE = PROCESSED_DIR / "vocabulary.json"

TOKENIZED_FILE = PROCESSED_DIR / "tokenized_captions.json"



PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


MIN_FREQUENCY = 1


print("=" * 60)
print("VOCABULARY BUILDING AND TOKENIZATION")
print("=" * 60)



with open(CAPTIONS_FILE, "r", encoding="utf-8") as file:
    captions_data = json.load(file)

print("\nTotal captions:", len(captions_data))



word_counter = Counter()

for item in captions_data:
    words = item["caption"].split()
    word_counter.update(words)


print("Unique words before filtering:", len(word_counter))



vocabulary = [PAD_TOKEN, UNK_TOKEN]

for word, frequency in word_counter.items():

    if frequency >= MIN_FREQUENCY:
        vocabulary.append(word)



vocabulary = list(dict.fromkeys(vocabulary))



word_to_index = {
    word: index
    for index, word in enumerate(vocabulary)
}


index_to_word = {
    index: word
    for word, index in word_to_index.items()
}


print("\nVocabulary size:", len(vocabulary))



tokenized_captions = []

for item in captions_data:

    words = item["caption"].split()

    token_ids = [
        word_to_index.get(word, word_to_index[UNK_TOKEN])
        for word in words
    ]

    tokenized_captions.append({
        "image": item["image"],
        "caption": item["caption"],
        "tokens": token_ids,
        "length": len(token_ids)
    })



vocab_data = {
    "word_to_index": word_to_index,
    "index_to_word": {
        str(index): word
        for index, word in index_to_word.items()
    },
    "vocabulary_size": len(vocabulary),
    "minimum_frequency": MIN_FREQUENCY
}

with open(VOCAB_FILE, "w", encoding="utf-8") as file:
    json.dump(vocab_data, file, indent=4)



with open(TOKENIZED_FILE, "w", encoding="utf-8") as file:
    json.dump(tokenized_captions, file, indent=4)



print("\nExample tokenization:")

if tokenized_captions:

    example = tokenized_captions[0]

    print("Original caption:")
    print(example["caption"])

    print("\nNumerical tokens:")
    print(example["tokens"])

    print("\nCaption length:", example["length"])


print("\nVocabulary saved at:", VOCAB_FILE)
print("Tokenized captions saved at:", TOKENIZED_FILE)

print("\n" + "=" * 60)
print("VOCABULARY BUILDING COMPLETED!")
print("=" * 60)
