import torch
import torch.nn as nn
from torch import nn, einsum

# helpers
def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

# pre-layernorm


# linformer attention
class LinformerAttention(nn.Module):
    def __init__(
        self,
        dim,
        heads=8,
        dim_head=None,
        seq_len=122,
        k=64,
        one_kv_head=False,
        share_kv=False,
        dropout=0.
    ):
        super().__init__()
        dim_head = default(dim_head, dim // heads)
        inner_dim = dim_head * heads
        self.heads = heads
        self.seq_len = seq_len
        self.k = k

        self.scale = dim_head ** -0.5
        self.to_q = nn.Linear(dim, inner_dim, bias=False)

        kv_heads = 1 if one_kv_head else heads
        kv_inner_dim = kv_heads * dim_head

        self.to_k = nn.Linear(dim, kv_inner_dim, bias=False)
        self.to_v = nn.Linear(dim, kv_inner_dim, bias=False) if not share_kv else self.to_k

        self.proj_k = nn.Parameter(torch.randn(heads, seq_len, k))
        self.proj_v = nn.Parameter(torch.randn(heads, seq_len, k)) if not share_kv else self.proj_k

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        b, n, _ = x.shape
        h = self.heads

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q = q.view(b, n, h, -1).permute(0, 2, 1, 3)
        k = k.view(b, n, h, -1).permute(0, 2, 1, 3)
        v = v.view(b, n, h, -1).permute(0, 2, 1, 3)

        k = einsum('b h n d, h n k -> b h k d', k, self.proj_k)
        v = einsum('b h n d, h n k -> b h k d', v, self.proj_v)

        q = q * self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        attn = sim.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = out.permute(0, 2, 1, 3).contiguous().view(b, n, -1)
        return self.to_out(out)

# main linformer class
class Linformer(nn.Module):
    def __init__(
        self,
        dim,
        seq_len,
        depth,
        heads,
        k=64,
        dim_head=None,
        one_kv_head=False,
        share_kv=False,
        dropout=0.
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, LinformerAttention(dim, heads=heads, dim_head=dim_head, seq_len=seq_len, k=k, one_kv_head=one_kv_head, share_kv=share_kv, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x
