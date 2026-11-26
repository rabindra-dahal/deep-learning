class CharTokenizer:
    def __init__(self):
        self.char_to_id = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_char = {0: "<PAD>", 1: "<UNK>"}

    def train(self, text):
        # Sort unique characters for deterministic ID assignment
        for ch in sorted(set(text)):
            if ch not in self.char_to_id:
                idx = len(self.char_to_id)
                self.char_to_id[ch] = idx
                self.id_to_char[idx] = ch

    def encode(self, text):
        print(self.char_to_id)
        # Every single character becomes one token ID
        return [self.char_to_id.get(ch, 1) for ch in text]

    def decode(self, ids):
        return "".join(self.id_to_char.get(idx, "<UNK>") for idx in ids)


corpus = "The cat sat on the mat.I love deep learning.The dog sat."

char_tok = CharTokenizer()
char_tok.train(corpus)
print("Char Encoded:", char_tok.encode("The dog sat."))   # Every letter gets an ID
print("Char Decoded:", char_tok.decode(char_tok.encode("The dog sat.")))

