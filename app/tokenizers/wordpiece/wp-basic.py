import re
from collections import defaultdict


class WordPieceTokenizer:
    def __init__(self, unk_token="[UNK]"):
        self.unk_token = unk_token
        self.vocab = {}          # token_str -> id
        self.id_to_token = {}    # id -> token_str

    def _pre_tokenize(self, text):
        """Split text into lowercase words and punctuation."""
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def _compute_pair_scores(self, splits, word_freqs):
        """Calculate WordPiece likelihood scores for adjacent token pairs."""
        letter_freqs = defaultdict(int)
        pair_freqs = defaultdict(int)

        for word, freq in word_freqs.items():
            split = splits[word]
            if len(split) == 1:
                letter_freqs[split[0]] += freq
                continue
            for i in range(len(split) - 1):
                pair = (split[i], split[i + 1])
                letter_freqs[split[i]] += freq
                pair_freqs[pair] += freq
            letter_freqs[split[-1]] += freq

        scores = {
            pair: freq / (letter_freqs[pair[0]] * letter_freqs[pair[1]])
            for pair, freq in pair_freqs.items()
        }
        return scores

    def _merge_pair(self, a, b, splits, word_freqs):
        """Merge token `a` and `b` across all word splits."""
        merged = a + (b[2:] if b.startswith("##") else b)
        for word in word_freqs:
            split = splits[word]
            if len(split) == 1:
                continue
            i = 0
            while i < len(split) - 1:
                if split[i] == a and split[i + 1] == b:
                    split = split[:i] + [merged] + split[i + 2 :]
                else:
                    i += 1
            splits[word] = split
        return splits

    def train(self, text, vocab_size):
        """Train WordPiece vocabulary on `text` up to `vocab_size`."""
        words = self._pre_tokenize(text)
        word_freqs = defaultdict(int)
        for w in words:
            word_freqs[w] += 1

        # 1. Build base character alphabet (with `##` for non-initial chars)
        alphabet = set()
        for word in word_freqs:
            alphabet.add(word[0])
            for char in word[1:]:
                alphabet.add(f"##{char}")

        vocab_list = [self.unk_token] + sorted(alphabet)

        # 2. Split every word into initial subwords: ['w', '##o', '##r', '##d']
        splits = {
            word: [word[0]] + [f"##{c}" for c in word[1:]]
            for word in word_freqs
        }

        # 3. Iteratively merge the highest-scoring pair
        while len(vocab_list) < vocab_size:
            scores = self._compute_pair_scores(splits, word_freqs)
            if not scores:
                break
            best_pair = max(scores, key=scores.get)
            splits = self._merge_pair(best_pair[0], best_pair[1], splits, word_freqs)
            new_token = best_pair[0] + (
                best_pair[1][2:] if best_pair[1].startswith("##") else best_pair[1]
            )
            vocab_list.append(new_token)

        self.vocab = {tok: idx for idx, tok in enumerate(vocab_list)}
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}

    def _encode_word(self, word):
        """Greedy longest-match-first tokenization for a single word."""
        tokens = []
        start = 0
        while start < len(word):
            end = len(word)
            cur_substr = None
            while start < end:
                substr = word[start:end]
                if start > 0:
                    substr = f"##{substr}"
                if substr in self.vocab:
                    cur_substr = substr
                    break
                end -= 1
            if cur_substr is None:
                return [self.unk_token]
            tokens.append(cur_substr)
            start = end
        return tokens

    def encode(self, text):
        """Convert text into a list of token IDs."""
        words = self._pre_tokenize(text)
        tokens = []
        for word in words:
            tokens.extend(self._encode_word(word))
        return [self.vocab[t] for t in tokens]

    def decode(self, ids):
        """Convert token IDs back into readable text."""
        tokens = [self.id_to_token[idx] for idx in ids]
        text = ""
        for tok in tokens:
            if tok.startswith("##"):
                text += tok[2:]
            else:
                text += (" " if text else "") + tok
        return text


# --- Example Usage ---
if __name__ == "__main__":
    training_text = (
        "hug hugs hugging hugged. "
        "pug pugs pun puns. "
        "wordpiece tokenizes words into subword pieces."
    )

    tokenizer = WordPieceTokenizer()
    tokenizer.train(training_text, vocab_size=45)

    sample = "hugging pugs and wordpieces"
    encoded_ids = tokenizer.encode(sample)
    tokens = [tokenizer.id_to_token[i] for i in encoded_ids]

    print("Tokens:", tokens)
    print("Encoded IDs:", encoded_ids)
    print("Decoded:", tokenizer.decode(encoded_ids))

