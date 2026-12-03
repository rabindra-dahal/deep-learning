import math
from collections import defaultdict


class SentencePieceTokenizer:
    def __init__(self, unk_token="<unk>"):
        self.unk_token = unk_token
        self.space_symbol = "▁"  # U+2581 Lower One Eighth Block
        self.vocab = {}          # token -> log_prob
        self.token_to_id = {}    # token -> id
        self.id_to_token = {}    # id -> token

    def _normalize(self, text):
        """Replace spaces with `▁` so whitespace is treated as a regular character."""
        text = " ".join(text.strip().split())
        return self.space_symbol + text.replace(" ", self.space_symbol)

    def _build_seed_vocab(self, normalized_text, max_subword_len=8):
        """Create an initial large vocabulary of characters + frequent substrings."""
        counts = defaultdict(int)
        n = len(normalized_text)

        # Count all characters (must keep all single chars so any text is encodable)
        chars = set(normalized_text)

        # Count candidate substrings up to max_subword_len
        for i in range(n):
            for length in range(1, min(max_subword_len, n - i) + 1):
                sub = normalized_text[i : i + length]
                counts[sub] += 1

        # Keep single characters + top substrings by frequency
        substrings = sorted(
            [s for s in counts if len(s) > 1 and counts[s] > 1],
            key=lambda s: counts[s] * len(s),
            reverse=True,
        )[:200]

        seed_tokens = sorted(chars) + substrings
        total = sum(counts[t] for t in seed_tokens)
        return {t: math.log(counts[t] / total) for t in seed_tokens}

    def _viterbi_segment(self, text, vocab):
        """Find the highest-probability segmentation of `text` using Viterbi."""
        n = len(text)
        best_score = [-float("inf")] * (n + 1)
        best_edge = [None] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            if best_score[i] == -float("inf"):
                continue
            for j in range(i + 1, n + 1):
                sub = text[i:j]
                if sub in vocab:
                    score = best_score[i] + vocab[sub]
                    if score > best_score[j]:
                        best_score[j] = score
                        best_edge[j] = i

        # Backtrack to reconstruct optimal subword tokens
        if best_edge[n] is None:
            return [self.unk_token], -100.0

        tokens = []
        idx = n
        while idx > 0:
            prev = best_edge[idx]
            tokens.append(text[prev:idx])
            idx = prev
        tokens.reverse()
        return tokens, best_score[n]

    def _em_step(self, text, vocab):
        """Update token log-probabilities based on Viterbi segmentation counts."""
        tokens, total_loss = self._viterbi_segment(text, vocab)
        counts = defaultdict(int)
        for tok in tokens:
            counts[tok] += 1

        total_tokens = sum(counts.values())
        new_vocab = {}
        for tok in vocab:
            # Keep single characters alive with small smoothing floor
            c = counts[tok] if counts[tok] > 0 else (0.1 if len(tok) == 1 else 0)
            if c > 0:
                new_vocab[tok] = math.log(c / total_tokens)
        return new_vocab, total_loss

    def train(self, text, vocab_size, shrink_factor=0.75):
        """Train Unigram SentencePiece model down to `vocab_size`."""
        norm_text = self._normalize(text)
        vocab = self._build_seed_vocab(norm_text)

        # Iteratively prune lowest-impact tokens until reaching target vocab_size
        while len(vocab) > vocab_size:
            vocab, base_loss = self._em_step(norm_text, vocab)
            if len(vocab) <= vocab_size:
                break

            # Score each multi-char token by how much corpus loss worsens if removed
            losses = {}
            for tok in list(vocab.keys()):
                if len(tok) == 1:
                    continue  # Never prune base single characters
                reduced_vocab = {k: v for k, v in vocab.items() if k != tok}
                _, new_loss = self._viterbi_segment(norm_text, reduced_vocab)
                losses[tok] = base_loss - new_loss  # Higher = more important

            if not losses:
                break

            # Keep top `shrink_factor` fraction of removable tokens
            sorted_tokens = sorted(losses, key=losses.get, reverse=True)
            keep_count = max(
                vocab_size - sum(1 for t in vocab if len(t) == 1),
                int(len(sorted_tokens) * shrink_factor),
            )
            tokens_to_keep = set(sorted_tokens[:keep_count])
            vocab = {
                k: v for k, v in vocab.items() if len(k) == 1 or k in tokens_to_keep
            }

        # Final EM pass and ID assignment
        vocab, _ = self._em_step(norm_text, vocab)
        self.vocab = vocab
        all_tokens = [self.unk_token] + sorted(vocab.keys(), key=lambda t: -vocab[t])
        self.token_to_id = {tok: idx for idx, tok in enumerate(all_tokens)}
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    def encode(self, text):
        """Normalize text and find the most probable token ID sequence."""
        norm_text = self._normalize(text)
        tokens, _ = self._viterbi_segment(norm_text, self.vocab)
        return [
            self.token_to_id.get(t, self.token_to_id[self.unk_token]) for t in tokens
        ]

    def decode(self, ids):
        """Convert token IDs back into exact original text."""
        tokens = [self.id_to_token[idx] for idx in ids]
        joined = "".join(tokens)
        return joined.replace(self.space_symbol, " ").lstrip()


# --- Example Usage ---
if __name__ == "__main__":
    training_text = (
        "sentencepiece treats spaces as normal characters. "
        "unigram language models prune subwords using viterbi decoding. "
        "sentencepiece is lossless and language independent."
    )

    tokenizer = SentencePieceTokenizer()
    tokenizer.train(training_text, vocab_size=45)

    sample = "sentencepiece is lossless"
    encoded_ids = tokenizer.encode(sample)
    tokens = [tokenizer.id_to_token[i] for i in encoded_ids]

    print("Tokens:", tokens)
    print("Encoded IDs:", encoded_ids)
    print("Decoded:", tokenizer.decode(encoded_ids))

