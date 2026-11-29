import re
from collections import Counter


class GPTStyleBPETokenizer:
    def __init__(self):
        # Maps (int, int) -> int (learned merge rules)
        self.merges = {}
        # Maps int -> bytes (vocabulary lookup for decoding)
        self.vocab = {}
        # Regex pattern (simplified GPT-2 style) to split text into chunks
        # Prevents merges from crossing spaces, punctuation, or word boundaries
        self.pattern = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""")

    def _get_pair_counts(self, word_sequences):
        # Count adjacent pairs WITHIN each word chunk independently (from your script)
        pairs = Counter()
        for ids in word_sequences:
            for pair in zip(ids, ids[1:]):
                pairs[pair] += 1
        return pairs

    def _merge_pair(self, word_sequences, pair, new_id):
        # Replace `pair` with `new_id` inside every word sequence
        merged_sequences = []
        p0, p1 = pair

        for ids in word_sequences:
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == p0 and ids[i + 1] == p1:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            merged_sequences.append(new_ids)

        return merged_sequences

    def train(self, text, vocab_size):
        assert vocab_size >= 256, "Vocab size must be at least 256."
        num_merges = vocab_size - 256

        # Step 1: Pre-tokenize text into isolated word/punctuation chunks
        chunks = re.findall(self.pattern, text)

        # Step 2: Convert each chunk into a sequence of raw UTF-8 byte IDs (0-255)
        word_sequences = [list(chunk.encode("utf-8")) for chunk in chunks]

        # Initialize base byte vocabulary
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}

        # Step 3: Iteratively merge the most frequent pair without crossing word boundaries
        for i in range(num_merges):
            pair_counts = self._get_pair_counts(word_sequences)
            if not pair_counts:
                break

            # Select the highest-frequency pair
            best_pair = pair_counts.most_common(1)[0][0]
            new_id = 256 + i

            # Apply merge across all chunks and store the rule
            word_sequences = self._merge_pair(word_sequences, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def _encode_chunk(self, chunk_bytes):
        # Encode a single isolated word chunk using learned merge priority
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            # Pick the pair that was learned earliest during training
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            new_id = self.merges[best_pair]
            # Reuse _merge_pair by wrapping single chunk in a list
            ids = self._merge_pair([ids], best_pair, new_id)[0]
        return ids

    def encode(self, text):
        # Split new text into the same word chunks, encode each independently, and flatten
        chunks = re.findall(self.pattern, text)
        token_ids = []
        for chunk in chunks:
            chunk_bytes = chunk.encode("utf-8")
            token_ids.extend(self._encode_chunk(chunk_bytes))
        return token_ids

    def decode(self, ids):
        # Join bytes for all IDs and decode back into a UTF-8 string
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")


# --- Example Usage ---
if __name__ == "__main__":
    training_text = "low lower lowest low low! " * 10

    tokenizer = GPTStyleBPETokenizer()
    tokenizer.train(training_text, vocab_size=265)

    sample = "lowest low!"
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print("Chunks:", re.findall(tokenizer.pattern, sample))
    print("Token IDs:", encoded)
    print("Decoded tokens:", [tokenizer.vocab[i].decode("utf-8") for i in encoded])
    print("Reconstructed:", decoded)

