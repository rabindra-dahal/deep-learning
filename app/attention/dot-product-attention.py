import torch
import torch.nn as nn
import torch.nn.functional as F

# Sample input
Q = torch.randn(2, 4, 8)
K = torch.randn(2, 4, 8)
V = torch.randn(2, 4, 8)

# Step 1: Calculate similarity between Q and K
scores = torch.matmul(Q, K.transpose(-2, -1))

# Step 2: Convert scores into probabilities
attention_weights = F.softmax(scores, dim=-1)

# Step 3: Multiply attention weights with V
output = torch.matmul(attention_weights, V)

print("Output Shape:", output.shape)
print("Attention Shape:", attention_weights.shape)
print("Output Data:\n", output)
print("Attention Data:\n", output)
print("Attention score:\n", output)
