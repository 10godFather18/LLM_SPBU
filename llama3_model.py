import math
import torch
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class LlamaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    seq_len: int
    norm_eps: float = 1e-5


class Linear(nn.Module):
    def __init__(self, in_f, out_f, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.empty(out_f)) if bias else None
        b = 1 / math.sqrt(in_f)
        nn.init.uniform_(self.weight, -b, b)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -b, b)

    def forward(self, x):
        y = x @ self.weight.t()
        return y + self.bias if self.bias is not None else y


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + self.eps)
        return x_norm * self.weight


class RoPE(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.seq_len = config.seq_len
        self.base = 10000.0
        self.head_dim = config.hidden_size // config.n_heads
        
        self.t = self.base ** (-2 * (torch.arange(0, self.head_dim // 2, dtype=torch.float32) - 1) / self.head_dim)
        
        self.range = torch.arange(self.seq_len, dtype=torch.float32)
        self.temp = self.range.view(-1, 1) * self.t.view(1, -1)
        
        self.cos = torch.cos(self.temp)
        self.sin = torch.sin(self.temp)

    def split(self, x):
        fh = x[..., :self.head_dim // 2]
        sh = x[..., self.head_dim // 2:]
        return fh, sh
    
    def rotate(self, x):
        first_half, second_half = self.split(x)
        return torch.cat(
            [
                first_half * self.cos + second_half * self.sin, 
                first_half * self.sin - second_half * self.cos
            ], 
            dim=-1
        )

    def forward(self, q, k):
        return self.rotate(q), self.rotate(k)


class SwiGLU(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        h, i = config.hidden_size, config.intermediate_size
        self.g = Linear(h, i)
        self.u = Linear(h, i)
        self.o = Linear(i, h)
    def forward(self, x):
        return self.o(torch.nn.functional.silu(self.g(x)) * self.u(x))


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        h, nh, nkh = config.hidden_size, config.n_heads, config.n_kv_heads
        d = h // nh
        nr = nh // nkh
        self.q = Linear(h, nh * d)
        self.k = Linear(h, nkh * d)
        self.v = Linear(h, nkh * d)
        self.o = Linear(nh * d, h)
        self.rope = RoPE(config)
        self.nh, self.nkh, self.d, self.nr = nh, nkh, d, nr

    def forward(self, x):
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.nh, self.d).transpose(1, 2)
        k = self.k(x).view(b, s, self.nkh, self.d).transpose(1, 2)
        v = self.v(x).view(b, s, self.nkh, self.d).transpose(1, 2)
        q, k = self.rope(q, k)
        if self.nr > 1:
            k = k.unsqueeze(2).repeat(1, 1, self.nr, 1, 1).reshape(b, self.nh, s, self.d)
            v = v.unsqueeze(2).repeat(1, 1, self.nr, 1, 1).reshape(b, self.nh, s, self.d)
        w = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        w = torch.nn.functional.softmax(w, dim=-1)
        y = (w @ v).transpose(1, 2).reshape(b, s, self.nh * self.d)
        return self.o(y)


class TransformerBlock(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.ln1 = RMSNorm(config.hidden_size, config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ln2 = RMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Llama3Model(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln = RMSNorm(config.hidden_size, config.norm_eps)
        self.head = Linear(config.hidden_size, config.vocab_size)

    def forward(self, ids):
        x = self.embed(ids)
        for l in self.layers:
            x = l(x)
        return {'logits': self.head(self.ln(x))}