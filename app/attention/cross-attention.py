import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CrossAttention(nn.Module):

    def __init__(self, embed_dim):

        super().__init__()

        # Step 1: Query projection
        self.query = nn.Linear(embed_dim, embed_dim)

        # Step 2: Key projection
        self.key = nn.Linear(embed_dim, embed_dim)

        # Step 3: Value projection
        self.value = nn.Linear(embed_dim, embed_dim)

        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, decoder_x, encoder_x):

        # Step 4: Query comes from decoder
        Q = self.query(decoder_x)

        # Step 5: Key and value come from encoder
        K = self.key(encoder_x)
        V = self.value(encoder_x)

        # Step 6: Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        scores = scores / math.sqrt(Q.size(-1))

        # Step 7: Normalize
        weights = F.softmax(scores, dim=-1)

        # Step 8: Weighted values
        output = weights @ V

        return self.output(output)


encoder_x = torch.randn(2, 20, 128)
decoder_x = torch.randn(2, 10, 128)

model = CrossAttention(128)

output = model(decoder_x, encoder_x)

print(output.shape)