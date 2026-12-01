import math
import re
from collections import defaultdict


class UnigramTokenizer:
    def __init__(self, unk_token="<unk>"):
        self.unk_token = unk_token
        self.vocab = {}          # token -> log_prob
        self.token_to_id = {}    # token -> id
        self.id_to_token = {}    # id -> token

    def _pre_tokenize(self, text):
        """Split text into words and punctuation with frequency counts."""
        words = re.findall(r"\w+|[^\w\s]", text.lower())
        word_freqs = defaultdict(int)
        for w in words:
            word_freqs[w] += 1
        return word_freqs

    def _build_seed_vocab(self, word_freqs, max_subword_len=8):
        """Build an initial seed vocabulary from all characters and frequent substrings."""
        sub_freqs = defaultdict(int)
        chars = set()

        for word, freq in word_freqs.items():
            chars.update(word)
            n = len(word)
            for i in range(n):
                for j in range(i + 1, min(i + max_subword_len, n) + 1):
                    sub_freqs[word[i:j]] += freq

        # Keep all single characters + top multi-character substrings
        multi_chars = sorted(
            [s for s in sub_freqs if len(s) > 1 and sub_freqs[s] > 1],
            key=lambda s: sub_freqs[s] * len(s),
            reverse=True,
        )[:250]

        seed_tokens = sorted(chars) + multi_chars
        total_freq = sum(sub_freqs[t] for t in seed_tokens)
        return {t: math.log(sub_freqs[t] / total_freq) for t in seed_tokens}

    @staticmethod
    def _log_sum_exp(a, b):
        """Numerically stable log(exp(a) + exp(b))."""
        if a == -float("inf"):
            return b
        if b == -float("inf"):
            return a
        if a > b:
            return a + math.log1p(math.exp(b - a))
        return b + math.log1p(math.exp(a - b))

    def _forward_backward(self, word, vocab):
        """Compute marginal log-likelihood and expected token counts across ALL segmentations."""
        n = len(word)
        # Forward pass: alpha[i] = log probability of all paths reaching index i
        alpha = [-float("inf")] * (n + 1)
        alpha[0] = 0.0
        for i in range(n):
            if alpha[i] == -float("inf"):
                continue
            for j in range(i + 1, n + 1):
                sub = word[i:j]
                if sub in vocab:
                    alpha[j] = self._log_sum_exp(alpha[j], alpha[i] + vocab[sub])

        total_log_prob = alpha[n]
        if total_log_prob == -float("inf"):
            return -float("inf"), {}

        # Backward pass: beta[i] = log probability of all paths from index i to n
        beta = [-float("inf")] * (n + 1)
        beta[n] = 0.0
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n + 1):
                sub = word[i:j]
                if sub in vocab and beta[j] != -float("inf"):
                    beta[i] = self._log_sum_exp(beta[i], vocab[sub] + beta[j])

        # Posterior expected count for each subword span (i, j)
        expected_counts = defaultdict(float)
        for i in range(n):
            if alpha[i] == -float("inf"):
                continue
            for j in range(i + 1, n + 1):
                sub = word[i:j]
                if sub in vocab and beta[j] != -float("inf"):
                    log_posterior = alpha[i] + vocab[sub] + beta[j] - total_log_prob
                    expected_counts[sub] += math.exp(log_posterior)

        return total_log_prob, expected_counts

    def _em_step(self, word_freqs, vocab):
        """Run one full Expectation-Maximization step over the corpus."""
        total_loss = 0.0
        global_expected = defaultdict(float)

        for word, freq in word_freqs.items():
            log_prob, exp_counts = self._forward_backward(word, vocab)
            if log_prob == -float("inf"):
                continue
            total_loss += freq * log_prob
            for tok, count in exp_counts.items():
                global_expected[tok] += freq * count

        # M-step: normalize expected counts into updated log probabilities
        total_expected = sum(global_expected.values())
        new_vocab = {}
        for tok in vocab:
            c = global_expected[tok]
            if c > 1e-6 or len(tok) == 1:
                new_vocab[tok] = math.log(max(c, 1e-6) / total_expected)

        return new_vocab, total_loss

    def _viterbi_encode_word(self, word):
        """Find the single highest-probability segmentation of a word."""
        n = len(word)
        best_score = [-float("inf")] * (n + 1)
        best_edge = [None] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            if best_score[i] == -float("inf"):
                continue
            for j in range(i + 1, n + 1):
                sub = word[i:j]
                if sub in self.vocab:
                    score = best_score[i] + self.vocab[sub]
                    if score > best_score[j]:
                        best_score[j] = score
                        best_edge[j] = i

        if best_edge[n] is None:
            return [self.unk_token]

        tokens = []
        idx = n
        while idx > 0:
            prev = best_edge[idx]
            tokens.append(word[prev:idx])
            idx = prev
        tokens.reverse()
        return tokens

    def train(self, text, vocab_size, shrink_factor=0.75, num_em_iters=2):
        """Train Unigram LM tokenizer using Forward-Backward EM and likelihood pruning."""
        word_freqs = self._pre_tokenize(text)
        vocab = self._build_seed_vocab(word_freqs)

        while len(vocab) > vocab_size:
            for _ in range(num_em_iters):
                vocab, base_loss = self._em_step(word_freqs, vocab)

            if len(vocab) <= vocab_size:
                break

            # Score each multi-character token by the likelihood drop if removed
            losses = {}
            for tok in list(vocab.keys()):
                if len(tok) == 1:
                    continue
                reduced_vocab = {k: v for k, v in vocab.items() if k != tok}
                _, new_loss = self._em_step(word_freqs, reduced_vocab)
                losses[tok] = base_loss - new_loss

            if not losses:
                break

            sorted_tokens = sorted(losses, key=losses.get, reverse=True)
            num_chars = sum(1 for t in vocab if len(t) == 1)
            keep_count = max(
                vocab_size - num_chars,
                int(len(sorted_tokens) * shrink_factor),
            )
            keep_set = set(sorted_tokens[:keep_count])
            vocab = {k: v for k, v in vocab.items() if len(k) == 1 or k in keep_set}

        # Final EM refinement
        vocab, _ = self._em_step(word_freqs, vocab)
        self.vocab = vocab

        ordered_tokens = [self.unk_token] + sorted(vocab.keys(), key=lambda t: -vocab[t])
        self.token_to_id = {tok: idx for idx, tok in enumerate(ordered_tokens)}
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    def encode(self, text):
        """Encode text into token IDs using Viterbi decoding."""
        words = re.findall(r"\w+|[^\w\s]", text.lower())
        tokens = []
        for word in words:
            tokens.extend(self._viterbi_encode_word(word))
        return [
            self.token_to_id.get(t, self.token_to_id[self.unk_token]) for t in tokens
        ]

    def decode(self, ids):
        """Decode token IDs back into text."""
        return " ".join(self.id_to_token[idx] for idx in ids)


# --- Example Usage ---
if __name__ == "__main__":
    training_text = (
        "unigram language models evaluate all possible subword segmentations. "
        "expectation maximization estimates subword probabilities across every path. "
        "unigram tokenization is used in models like t5 and albert."
    )

    tokenizer = UnigramTokenizer()
    tokenizer.train(training_text, vocab_size=45)

    sample = "unigram tokenization models"
    encoded_ids = tokenizer.encode(sample)
    tokens = [tokenizer.id_to_token[i] for i in encoded_ids]

    print("Tokens:", tokens)
    print("Encoded IDs:", encoded_ids)
    print("Decoded:", tokenizer.decode(encoded_ids))
