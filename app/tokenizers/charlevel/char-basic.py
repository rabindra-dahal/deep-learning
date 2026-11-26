
# Character-level tokenizer

text = "hello world"

# Step 1: Extract unique characters
vocab = sorted(set(text))

# Step 2: Create character-to-ID mapping
char_to_id = {
    char: idx
    for idx, char in enumerate(vocab)
}

# Step 3: Create ID-to-character mapping
id_to_char = {
    idx: char
    for char, idx in char_to_id.items()
}

# Step 4: Encode text into token IDs
encoded = [
    char_to_id[char]
    for char in text
]

# Step 5: Decode token IDs into text
decoded = "".join(
    id_to_char[idx]
    for idx in encoded
)

print("Vocabulary:", vocab)
print("Mapping:", char_to_id)
print("Encoded:", encoded)
print("Decoded:", decoded)

