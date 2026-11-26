import re

class WordTokenizer:
    def __init__(self):
        # Special tokens for padding and unknown words
        self.word_to_id = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_word = {0: "<PAD>", 1: "<UNK>"}

    def _tokenize(self, text):
        # Split into words and punctuation (e.g., "Hello, world!" -> ['hello', ',', 'world', '!'])
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def train(self, text):
        words = self._tokenize(text)
        # Add every unique word to the vocabulary
        for word in words:
            if word not in self.word_to_id:
                idx = len(self.word_to_id)
                self.word_to_id[word] = idx
                self.id_to_word[idx] = word

    def encode(self, text):
        # Map known words to IDs; fallback to <UNK> (1) if unseen
        return [self.word_to_id.get(w, 1) for w in self._tokenize(text)]

    def decode(self, ids):
        return " ".join(self.id_to_word.get(idx, "<UNK>") for idx in ids)
        
corpus = "The cat sat on the mat."
cp1 = "I love deep learning"

word_tok = WordTokenizer()
word_tok.train(corpus)
print("Word Encoded:", word_tok.encode("The dog sat."))   # 'dog' -> 1 (<UNK>)
print("Word Decoded:", word_tok.decode(word_tok.encode("The dog sat.")))


