import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V):

    # Step 1: Get embedding dimension
    d_k = Q.size(-1)

    # Step 2: Calculate similarity scores
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # Step 3: Scale scores
    scores = scores / math.sqrt(d_k)

    # Step 4: Apply softmax
    attention_weights = F.softmax(scores, dim=-1)

    # Step 5: Calculate weighted values
    output = torch.matmul(attention_weights, V)

    return output, attention_weights


Q = torch.randn(2, 4, 8)
K = torch.randn(2, 4, 8)
V = torch.randn(2, 4, 8)

output, weights = scaled_dot_product_attention(Q, K, V)

print(output.shape)
