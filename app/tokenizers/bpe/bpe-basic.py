
from collections import Counter

# Training data represented as characters
words = [
    "low",
    "lower",
    "lowest",
    "low",
    "low"
]

# Step 1: Convert words into character sequences
word_tokens = [
    list(word) for word in words
]

print("Initial tokens:")
print(word_tokens)


# Step 2: Find the most frequent adjacent pair
def get_pair_counts(sequences):

    pairs = Counter()

    for tokens in sequences:

        # Examine every adjacent pair
        for i in range(len(tokens) - 1):

            pair = (tokens[i], tokens[i + 1])

            pairs[pair] += 1

    return pairs


# Step 3: Merge a selected pair
def merge_pair(sequences, pair):

    merged_sequences = []

    for tokens in sequences:

        new_tokens = []
        i = 0

        while i < len(tokens):

            # Check whether the current pair matches
            if (
                i < len(tokens) - 1
                and (tokens[i], tokens[i + 1]) == pair
            ):

                # Merge two tokens into one
                new_tokens.append(tokens[i] + tokens[i + 1])

                i += 2

            else:

                new_tokens.append(tokens[i])
                i += 1

        merged_sequences.append(new_tokens)

    return merged_sequences


# Step 4: Train BPE using repeated merging
merges = []

for step in range(5):

    pair_counts = get_pair_counts(word_tokens)

    # Stop if no adjacent pairs exist
    if not pair_counts:
        break

    # Select the most frequent pair
    best_pair = pair_counts.most_common(1)[0][0]

    # Merge the selected pair
    word_tokens = merge_pair(word_tokens, best_pair)

    merges.append(best_pair)

    print("Merge:", best_pair)
    print("Result:", word_tokens)


# Apply learned BPE merges to a new word

def bpe_encode(word, merges):

    # Start with individual characters
    tokens = list(word)

    # Apply merges in their learned order
    for pair in merges:

        tokens = merge_pair([tokens], pair)[0]

    return tokens


# Encode new words
print(bpe_encode("lower", merges))
print(bpe_encode("lowest", merges))

