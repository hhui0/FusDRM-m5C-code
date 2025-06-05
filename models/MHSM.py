import torch
import torch.nn as nn

class MHSM(nn.Module):
    def __init__(self, embed_dim1, embed_dim2, embed_dim3, num_heads):
        super(MHSM, self).__init__()
        self.attention1 = nn.MultiheadAttention(embed_dim=embed_dim1, num_heads=num_heads,batch_first=True)
        self.attention2 = nn.MultiheadAttention(embed_dim=embed_dim2, num_heads=num_heads,batch_first=True)
        self.attention3 = nn.MultiheadAttention(embed_dim=embed_dim3, num_heads=num_heads,batch_first=True)

    def forward(self, x1, x2, x3):
        identity1, identity2, identity3 = x1, x2, x3
        x1, _ = self.attention1(x1, x1, x1)
        x2, _ = self.attention2(x2, x2, x2)
        x3, _ = self.attention3(x3, x3, x3)
        x1 += identity1
        x2 += identity2
        x3 += identity3
        return x1, x2, x3 