"""Frozen Wan, a trainable rendering branch, context gates and optional LoRA."""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers import (DiTBlock, GatedContextAttention, Head, VaceWanModel,
                     initialize_vace_from_dit, precompute_freqs_cis_3d,
                     sinusoidal_embedding_1d)


@dataclass(frozen=True)
class Shape:
    width: int = 5120
    heads: int = 40
    mlp: int = 13824
    text: int = 4096
    time: int = 256


SMALL = Shape(24, 1, 48, 16, 16)
TAPS = tuple(range(0, 40, 5))
KEEP = {"all": range(8), "none": (), "first4": range(4), "last4": range(4, 8)}


class Backbone(nn.Module):
    def __init__(self, shape):
        super().__init__()
        dim, num_heads, ffn_dim = shape.width, shape.heads, shape.mlp
        text_dim, freq_dim = shape.text, shape.time
        in_dim, out_dim, num_layers = 16, 16, 40
        has_image_input, patch_size, eps = False, (1, 2, 2), 1e-6
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
                for _ in range(num_layers)
            ]
        )
        self.head = Head(dim, out_dim, patch_size, eps)

    def load_wan(self, directory):
        """Load native Wan DiT shards, discarding the stock control branch."""
        from safetensors import safe_open
        params = dict(self.named_parameters())
        remaining = set(params)
        for file in sorted(Path(directory).glob("*.safetensors")):
            with safe_open(str(file), framework="pt", device="cpu") as source:
                for key in source.keys():
                    if key.startswith("vace"):
                        continue
                    if key not in remaining:
                        raise ValueError(f"Unexpected or repeated DiT parameter: {key}")
                    value = source.get_tensor(key)
                    if value.shape != params[key].shape:
                        raise ValueError(f"Shape mismatch: {key}")
                    with torch.no_grad():
                        params[key].copy_(value)
                    remaining.remove(key)
        if remaining:
            raise ValueError(f"Missing {len(remaining)} DiT parameters")


class LowRank(nn.Module):
    """Alpha equals rank, so the residual has scale one."""
    def __init__(self, linear, rank=8):
        super().__init__()
        self.fixed = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.fixed(x) + self.up(self.down(x))


def position_grid(freq, t, h, w, reference=False):
    # References occupy negative time indices and a separate vertical range.
    time = freq[0][-t:] if reference else freq[0][:t]
    height = freq[1][h:2*h] if reference else freq[1][:h]
    grid = (time[:, None, None].expand(t, h, w, -1),
            height[None, :, None].expand(t, h, w, -1),
            freq[2][None, None, :w].expand(t, h, w, -1))
    return torch.cat(grid, dim=-1).reshape(t*h*w, 1, -1)


class Generator(nn.Module):
    def __init__(self, shape=SMALL, weights=None, recompute=False):
        super().__init__()
        self.shape = shape
        self.recompute = recompute
        if shape == Shape() and weights is None:
            raise ValueError("Supply a directory of pretrained Wan weights.")
        self.dit = Backbone(shape)
        if weights is not None:
            self.dit.load_wan(weights)
        self.dit.requires_grad_(False)
        self.control = VaceWanModel(vace_layers=TAPS, dim=shape.width,
                                    num_heads=shape.heads, ffn_dim=shape.mlp)
        initialize_vace_from_dit(self.control, self.dit)
        for block in self.dit.blocks:
            attn = block.self_attn
            attn.attn = GatedContextAttention(attn.attn)
        dim = shape.width // shape.heads
        self.freq = precompute_freqs_cis_3d(dim)
        self.ref_freq = (precompute_freqs_cis_3d(dim, -1024, 0)[0], *self.freq[1:])

    def add_adapters(self):
        if any(isinstance(m, LowRank) for m in self.modules()):
            raise RuntimeError("LoRA is already enabled")
        for block in self.dit.blocks:
            for attn in (block.self_attn, block.cross_attn):
                for key in ("q", "k", "v", "o"):
                    linear = getattr(attn, key)
                    setattr(attn, key, LowRank(linear).to(linear.weight.device))
            for k in (0, 2):
                block.ffn[k] = LowRank(block.ffn[k]).to(block.ffn[k].weight.device)

    def optimizer(self):
        groups = [dict(params=self.control.parameters(), lr=2.82842712474619e-5),
                  dict(params=[b.self_attn.attn.gates for b in self.dit.blocks],
                       lr=2.82842712474619e-3, weight_decay=0.)]
        adapters = [p for m in self.modules() if isinstance(m, LowRank)
                    for p in (m.down.weight, m.up.weight)]
        if adapters:
            groups.append(dict(params=adapters, lr=1e-4))
        return torch.optim.AdamW(groups, weight_decay=.01, foreach=False)

    def forward(self, target, sigma, batch, *, zero=False, keep="all"):
        ref, history, text = (batch[k] for k in ("reference", "history", "text"))
        nr, nt, nh = ref.size(2), target.size(2), history.size(2)
        if min(nr, nh) < 1 or nt < 2 or target.size(3)%2 or target.size(4)%2:
            raise ValueError("Expected references, history, at least two target slots and even H,W.")
        rendering, white = batch["render"], batch["white"]
        expected = (*target.shape[:2], nt+nh, *target.shape[3:])
        if rendering.shape != expected or white.shape != expected:
            raise ValueError(f"Expected render and white of shape {expected}")
        if zero:
            rendering = torch.zeros_like(rendering)
        padding = rendering.new_zeros(rendering.size(0), 64, *rendering.shape[2:])
        control = torch.cat([rendering, white, padding], dim=1)
        x = self.dit.patch_embedding(torch.cat([ref, target, history], dim=2))
        b, _, frames, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        begin, end = nr*h*w, (nr+nt)*h*w
        times = x.new_zeros(frames, dtype=torch.float32)
        times[nr+1:nr+nt] = 1000*sigma
        emb = sinusoidal_embedding_1d(self.shape.time, times.repeat_interleave(h*w))
        t = self.dit.time_embedding(emb.unsqueeze(0).to(x.dtype))
        mod = self.dit.time_projection(t).unflatten(2, (6, self.shape.width))
        context = self.dit.text_embedding(text)
        pos = torch.cat([position_grid(self.ref_freq, nr, h, w, True),
                         position_grid(self.freq, nt+nh, h, w)]).to(x.device)
        redo = self.recompute and torch.is_grad_enabled()
        hints = self.control(x[:, begin:], control, context, mod[:, begin:], pos[begin:], redo)
        for layer, block in enumerate(self.dit.blocks):
            block.self_attn.attn.layout = (begin, end-begin, nh*h*w)
            if redo:
                x = checkpoint(block, x, context, mod, pos, use_reentrant=False)
            else:
                x = block(x, context, mod, pos)
            slot = self.control.vace_layers_mapping.get(layer)
            if slot in KEEP[keep]:
                x = torch.cat([x[:, :begin], x[:, begin:]+hints[slot]], dim=1)
        out = self.dit.head(x[:, begin:end], t[:, begin:end])
        return (out.reshape(b, nt, h, w, 2, 2, 16)
                .permute(0, 6, 1, 2, 4, 3, 5).reshape_as(target))
