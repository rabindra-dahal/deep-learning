import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CausalSelfAttention(nn.Module):

    def __init__(self, embed_dim):

        super().__init__()

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        B, T, C = x.shape

        # Step 1: Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Step 2: Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Step 3: Scale scores
        scores = scores / math.sqrt(C)

        # Step 4: Create lower triangular causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device))

        # Step 5: Mask future tokens
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # Step 6: Apply softmax
        weights = F.softmax(scores, dim=-1)

        # Step 7: Calculate output
        output = weights @ V

        return output


x = torch.randn(2, 10, 64)

model = CausalSelfAttention(64)

output = model(x)

print(output.shape)
