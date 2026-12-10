import torch
import torch.nn as nn
import torch.nn.functional as F

class AdditiveAttention(nn.Module):

    def __init__(self, embed_dim):

        super().__init__()

        # Step 1: Learnable projections
        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wk = nn.Linear(embed_dim, embed_dim)

        # Step 2: Learnable scoring layer
        self.score = nn.Linear(embed_dim, 1)

    def forward(self, Q, K, V):

        # Step 3: Project queries and keys
        q = self.Wq(Q).unsqueeze(2)
        k = self.Wk(K).unsqueeze(1)

        # Step 4: Combine query and key
        energy = torch.tanh(q + k)

        # Step 5: Calculate attention scores
        scores = self.score(energy).squeeze(-1)

        # Step 6: Normalize scores
        weights = F.softmax(scores, dim=-1)

        # Step 7: Weighted sum
        output = weights @ V

        return output, weights


Q = torch.randn(2, 3, 64)
K = torch.randn(2, 5, 64)
V = torch.randn(2, 5, 64)

model = AdditiveAttention(64)

output, weights = model(Q, K, V)

print(output.shape)
