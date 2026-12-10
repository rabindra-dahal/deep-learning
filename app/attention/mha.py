import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):

        super().__init__()

        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Step 1: Q, K, V projections
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)

        # Step 2: Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        B, T, C = x.shape

        # Step 3: Generate Q, K, V
        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B, T, 3, self.num_heads, self.head_dim
        )

        # Step 4: Separate Q, K, V
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        # Shapes: [B, heads, T, head_dim]

        # Step 5: Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        # Step 6: Scale scores
        scores = scores / math.sqrt(self.head_dim)

        # Step 7: Softmax
        weights = F.softmax(scores, dim=-1)

        # Step 8: Weighted sum
        output = weights @ v

        # Step 9: Combine attention heads
        output = output.transpose(1, 2).contiguous()

        output = output.reshape(B, T, C)

        # Step 10: Final projection
        output = self.out_proj(output)

        return output


x = torch.randn(2, 10, 128)

model = MultiHeadAttention(
    embed_dim=128,
    num_heads=8
)

output = model(x)

print(output.shape)
