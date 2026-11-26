
# Word-level tokenizer

text = "I love deep learning"

# Step 1: Split text into words
tokens = text.split()

# Step 2: Build vocabulary
vocab = sorted(set(tokens))

# Step 3: Create word-to-ID mapping
word_to_id = {
    word: idx
    for idx, word in enumerate(vocab)
}

# Step 4: Encode words
encoded = [
    word_to_id[word]
    for word in tokens
]

# Step 5: Decode IDs
id_to_word = {
    idx: word
    for word, idx in word_to_id.items()
}

decoded = " ".join(
    id_to_word[idx]
    for idx in encoded
)

print("Tokens:", tokens)
print("Vocabulary:", vocab)
print("Encoded:", encoded)
print("Decoded:", decoded)

