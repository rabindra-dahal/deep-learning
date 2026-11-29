class BPETokenizer:
    def __init__(self):
        # Maps a pair of token IDs (int, int) -> new merged token ID (int)
        self.merges = {}
        # Maps every token ID (int) -> its raw UTF-8 byte sequence (bytes)
        self.vocab = {}

    def _get_stats(self, ids):
        # Count the frequency of every adjacent pair of token IDs
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids, pair, idx):
        # Replace every consecutive occurrence of `pair` with the new token ID `idx`
        new_ids = []
        i = 0
        while i < len(ids):
            # Check if current and next token match the target pair (avoiding index out of bounds)
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(idx)
                i += 2  # Skip both tokens since they are now merged
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def train(self, text, vocab_size):
        # First 256 IDs (0-255) are reserved for raw single UTF-8 bytes
        assert vocab_size >= 256, "Vocab size must be at least 256 (base UTF-8 bytes)."
        num_merges = vocab_size - 256

        # Convert raw text string into a list of integers (0-255)
        ids = list(text.encode("utf-8"))

        # Initialize base vocabulary with all 256 possible single bytes
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}

        for i in range(num_merges):
            stats = self._get_stats(ids)
            if not stats:
                break  # Stop early if there are no more adjacent pairs left to merge

            # Greedily select the single most frequent adjacent pair
            pair = max(stats, key=stats.get)
            idx = 256 + i  # Assign the next available integer ID

            # Apply the merge to the training sequence and record it
            ids = self._merge(ids, pair, idx)
            self.merges[pair] = idx
            # Concatenate the byte representations of both tokens to build the new token's bytes
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text):
        # Start by converting input text into raw UTF-8 byte IDs
        ids = list(text.encode("utf-8"))

        while len(ids) >= 2:
            stats = self._get_stats(ids)
            # Find the existing pair with the LOWEST merge ID (meaning it was learned earliest in training)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))

            # If none of the current pairs exist in our learned merges, encoding is complete
            if pair not in self.merges:
                break

            idx = self.merges[pair]
            ids = self._merge(ids, pair, idx)
        return ids

    def decode(self, ids):
        # Look up the byte sequence for each ID and join them into one byte string
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        # Decode UTF-8 bytes back to text; 'replace' handles invalid byte sequences safely
        return raw_bytes.decode("utf-8", errors="replace")


# --- Example Usage ---
if __name__ == "__main__":
    training_text = (
        "Byte pair encoding is a simple data compression and tokenization algorithm. "
        "It iteratively merges the most frequent pairs of bytes into new tokens."
    )

    tokenizer = BPETokenizer()
    # Train with 256 base bytes + 24 learned merges = 280 total tokens
    tokenizer.train(training_text, vocab_size=280)

    sample = "Byte pair tokenization!"
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print("Original:", sample)
    print("Token IDs:", encoded)
    print("Decoded:", decoded)

