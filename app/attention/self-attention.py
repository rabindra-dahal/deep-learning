import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):

    def __init__(self, embed_dim):

        super().__init__()

        # Step 1: Create Q, K, V projections
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        # x shape: [batch, sequence, embedding]

        # Step 2: Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Step 3: Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Step 4: Scale scores
        scores = scores / math.sqrt(Q.size(-1))

        # Step 5: Apply softmax
        weights = F.softmax(scores, dim=-1)

        # Step 6: Generate output
        output = weights @ V

        return output


x = torch.randn(2, 10, 64)

model = SelfAttention(embed_dim=64)

output = model(x)

print(output.shape)
