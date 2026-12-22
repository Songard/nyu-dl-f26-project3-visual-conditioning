"""Wan blocks adapted from Microsoft Latent Spatial Memory, Mirage (see LICENSE).
Only the latent-video path is needed. Attention uses PyTorch's SDPA.
"""
import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position, dtype=torch.float64):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(
    dim: int, start: int = 0, end: int = 1024, theta: float = 10000.0
):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), start, end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, start, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, start, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(
    dim: int,
    start: int = 0,
    end: int = 1024,
    theta: float = 10000.0,
    inverse: bool = False,
):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    indices = torch.arange(start, end, device=freqs.device)
    if inverse:
        indices = indices.flip(0)
    freqs = torch.outer(indices, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = x.unflatten(-1, (num_heads, -1))
    x_out = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)
    )
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight.to(dtype)


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        def heads(x):
            return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        attended = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
        return attended.transpose(1, 2).flatten(2)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)


class CrossAttention(SelfAttention):
    def __init__(self, dim, num_heads, eps, has_image_input):
        if has_image_input:
            raise ValueError("This implementation uses text cross-attention only.")
        super().__init__(dim, num_heads, eps)

    def forward(self, x, context):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(context))
        return self.o(self.attn(q, k, self.v(context)))


class GateModule(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):
    def __init__(
        self,
        has_image_input: bool,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input
        )
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(self, x, context, t_mod, freqs):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class Head(nn.Module):
    def __init__(
        self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (
                self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod.unsqueeze(2)
            ).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            shift, scale = (
                self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
            ).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


class GatedContextAttention(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.gates = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.layout = None

    def forward(self, q, k, v):
        if self.layout is None:
            raise RuntimeError("Context attention layout must be specified per forward")
        nr, nt, np = self.layout
        if q.shape[1] != nr + nt + np or k.shape != q.shape or v.shape != q.shape:
            raise ValueError((self.layout, q.shape, k.shape, v.shape))
        end = nr + nt
        qt, kt, vt = q[:, nr:end], k[:, nr:end], v[:, nr:end]
        base = self.original(qt, kt, vt)
        out = base
        # Each gate blends the change from jointly normalized context attention.
        if nr:
            joined = self.original(qt, k[:, :end], v[:, :end])
            out = out + self.gates[0].tanh().to(base.dtype) * (joined - base)
        if np:
            joined = self.original(qt, k[:, nr:], v[:, nr:])
            out = out + self.gates[1].tanh().to(base.dtype) * (joined - base)
        pieces = []
        if nr:
            pieces.append(self.original(q[:, :nr], k[:, :nr], v[:, :nr]))
        pieces.append(out)
        if np:
            pieces.append(self.original(q[:, end:], k[:, end:], v[:, end:]))
        return torch.cat(pieces, dim=1)


class VaceWanAttentionBlock(DiTBlock):
    def __init__(self, has_image_input, dim, num_heads, ffn_dim, eps=1e-6, block_id=0):
        super().__init__(has_image_input, dim, num_heads, ffn_dim, eps=eps)
        self.block_id = block_id
        if block_id == 0:
            self.before_proj = torch.nn.Linear(self.dim, self.dim)
        self.after_proj = torch.nn.Linear(self.dim, self.dim)

    def forward(self, c, x, context, t_mod, freqs):
        if self.block_id == 0:
            c = self.before_proj(c) + x
            all_c = []
        else:
            all_c = list(torch.unbind(c))
            c = all_c.pop(-1)
        c = super().forward(c, context, t_mod, freqs)
        c_skip = self.after_proj(c)
        all_c += [c_skip, c]
        c = torch.stack(all_c)
        return c


class VaceWanModel(torch.nn.Module):
    def __init__(
        self,
        vace_layers=(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28),
        vace_in_dim=96,
        patch_size=(1, 2, 2),
        has_image_input=False,
        dim=1536,
        num_heads=12,
        ffn_dim=8960,
        eps=1e-6,
        use_reentrant=False,
    ):
        super().__init__()
        self.vace_layers = vace_layers
        self.vace_in_dim = vace_in_dim
        self.vace_layers_mapping = {i: n for n, i in enumerate(self.vace_layers)}

        self.vace_blocks = torch.nn.ModuleList(
            [
                VaceWanAttentionBlock(
                    has_image_input, dim, num_heads, ffn_dim, eps, block_id=i
                )
                for i in self.vace_layers
            ]
        )

        self.vace_patch_embedding = torch.nn.Conv3d(
            vace_in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        self.use_reentrant = use_reentrant

    def forward(self, x, control, context, t_mod, freqs, recompute=False):
        c = self.vace_patch_embedding(control).flatten(2).transpose(1, 2)
        if c.shape != x.shape:
            raise ValueError("Control grid must align with the target and history.")
        for block in self.vace_blocks:
            if recompute:
                c = checkpoint(block, c, x, context, t_mod, freqs, use_reentrant=False)
            else:
                c = block(c, x, context, t_mod, freqs)
        return torch.unbind(c)[:-1]


def initialize_vace_from_dit(vace: VaceWanModel, dit: nn.Module) -> None:
    for block, layer in zip(vace.vace_blocks, vace.vace_layers):
        missing, unexpected = block.load_state_dict(
            dit.blocks[layer].state_dict(), strict=False
        )
        projections = {
            "before_proj.weight",
            "before_proj.bias",
            "after_proj.weight",
            "after_proj.bias",
        }
        if unexpected or set(missing) - projections:
            raise ValueError(
                f"Incompatible DiT block {layer}: {missing=}, {unexpected=}"
            )
        if hasattr(block, "before_proj"):
            nn.init.zeros_(block.before_proj.weight)
            nn.init.zeros_(block.before_proj.bias)
        nn.init.zeros_(block.after_proj.weight)
        nn.init.zeros_(block.after_proj.bias)
