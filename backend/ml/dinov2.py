"""DINOv2 vision transformer from Hugging Face `Dinov2Model` or timm weights, without those packages.

Used for the pathology encoders of ml/mil.py: Phikon-v2 (ViT-L/16), Midnight-12k (ViT-g/14),
Virchow2 (ViT-H/14) and Pathryoshka-B (ViT-B/14). The last two have register tokens.
"""

from __future__ import annotations

import torch
from torch import nn


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.weights_in, self.weights_out = nn.Linear(dim, 2 * hidden), nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.weights_in(x).chunk(2, dim=-1)
        return self.weights_out(nn.functional.silu(a) * b)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(nn.functional.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp: nn.Module) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.query, self.key, self.value, self.out = (nn.Linear(dim, dim) for _ in range(4))
        self.scale1, self.scale2 = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.ones(dim))
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        n, t, d = y.shape
        q, k, v = (f(y).view(n, t, self.heads, -1).transpose(1, 2) for f in (self.query, self.key, self.value))
        y = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)
        x = x + self.scale1 * self.out(y)
        return x + self.scale2 * self.mlp(self.norm2(x))


class Dinov2(nn.Module):
    """Class token of the last layer; with ``patch_mean`` the mean of the patch tokens is appended.

    ``positions`` may cover the patches only, the class token and the patches, or the register tokens too.
    """

    def __init__(self, dim: int, depth: int, heads: int, patch: int, positions: int, hidden: int, swiglu: bool,
                 patch_mean: bool = False, registers: int = 0) -> None:
        super().__init__()
        self.patch_mean = patch_mean
        self.registers = nn.Parameter(torch.zeros(1, registers, dim))
        self.prefix = 1 + registers  # tokens before the patches
        # Those of them that have a position: the rest of the positions is a square grid.
        self.placed = next(n for n in (1, self.prefix, 0) if round((positions - n) ** 0.5) ** 2 == positions - n)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, positions, dim))
        self.proj = nn.Conv2d(3, dim, patch, patch)
        self.blocks = nn.ModuleList(Block(dim, heads, (SwiGLU if swiglu else Mlp)(dim, hidden)) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def positions(self, h: int, w: int) -> torch.Tensor:
        """(1, tokens, dim) for a grid of h x w patches; zero for the tokens without a position."""
        first, grid = self.pos[:, : self.placed], self.pos[:, self.placed :]
        first = nn.functional.pad(first, (0, 0, 0, self.prefix - self.placed))
        side = round(grid.shape[1] ** 0.5)
        if (h, w) == (side, side):
            return torch.cat([first, grid], 1)
        grid = grid.reshape(1, side, side, -1).permute(0, 3, 1, 2).float()
        grid = nn.functional.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False)
        return torch.cat([first, grid.permute(0, 2, 3, 1).flatten(1, 2).to(self.pos.dtype)], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        h, w = x.shape[2:]
        first = torch.cat([self.cls, self.registers], 1).expand(len(x), -1, -1)
        x = torch.cat([first, x.flatten(2).transpose(1, 2)], 1) + self.positions(h, w)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, self.prefix :].mean(1)], 1) if self.patch_mean else x[:, 0]


_NAMES = {
    "norm1": "norm1", "norm2": "norm2", "query": "attention.attention.query", "key": "attention.attention.key",
    "value": "attention.attention.value", "out": "attention.output.dense",
}


def dinov2_from_hf(state: dict[str, torch.Tensor], heads: int, patch_mean: bool = False) -> Dinov2:
    """Sizes are read off the weights; only the number of heads is not in them."""
    state = {k.removeprefix("dinov2."): v for k, v in state.items()}
    conv, pos = state["embeddings.patch_embeddings.projection.weight"], state["embeddings.position_embeddings"]
    depth = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("encoder.layer."))
    swiglu = "encoder.layer.0.mlp.weights_in.weight" in state
    hidden = (state["encoder.layer.0.mlp.weights_out.weight"].shape[1] if swiglu
              else state["encoder.layer.0.mlp.fc1.weight"].shape[0])
    model = Dinov2(conv.shape[0], depth, heads, conv.shape[2], pos.shape[1], hidden, swiglu, patch_mean)
    new = {"cls": state["embeddings.cls_token"], "pos": pos, "registers": model.registers.data}
    for p in ("weight", "bias"):
        new[f"proj.{p}"] = state[f"embeddings.patch_embeddings.projection.{p}"]
        new[f"norm.{p}"] = state[f"layernorm.{p}"]
        for i in range(depth):
            names = {**_NAMES, **{f"mlp.{m}": f"mlp.{m}" for m in
                                  (("weights_in", "weights_out") if swiglu else ("fc1", "fc2"))}}
            for ours, theirs in names.items():
                new[f"blocks.{i}.{ours}.{p}"] = state[f"encoder.layer.{i}.{theirs}.{p}"]
    for i in range(depth):
        for s in (1, 2):
            new[f"blocks.{i}.scale{s}"] = state[f"encoder.layer.{i}.layer_scale{s}.lambda1"]
    model.load_state_dict(new)
    return model


def dinov2_from_timm(state: dict[str, torch.Tensor], heads: int, patch_mean: bool = False) -> Dinov2:
    """timm VisionTransformer weights: MLP with GELU, or SwiGLUPacked with SiLU when fc1 is twice as wide as fc2."""
    conv, pos, registers = state["patch_embed.proj.weight"], state["pos_embed"], state["reg_token"]
    depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    hidden = state["blocks.0.mlp.fc2.weight"].shape[1]
    swiglu = state["blocks.0.mlp.fc1.weight"].shape[0] == 2 * hidden
    model = Dinov2(conv.shape[0], depth, heads, conv.shape[2], pos.shape[1], hidden, swiglu, patch_mean,
                   registers.shape[1])
    new = {"cls": state["cls_token"], "pos": pos, "registers": registers}
    names = {"norm1": "norm1", "norm2": "norm2", "out": "attn.proj",
             "mlp.weights_in" if swiglu else "mlp.fc1": "mlp.fc1", "mlp.weights_out" if swiglu else "mlp.fc2": "mlp.fc2"}
    for p in ("weight", "bias"):
        new[f"proj.{p}"], new[f"norm.{p}"] = state[f"patch_embed.proj.{p}"], state[f"norm.{p}"]
        for i in range(depth):
            for ours, theirs in names.items():
                new[f"blocks.{i}.{ours}.{p}"] = state[f"blocks.{i}.{theirs}.{p}"]
            parts = state[f"blocks.{i}.attn.qkv.{p}"].chunk(3)
            new.update({f"blocks.{i}.{n}.{p}": v for n, v in zip(("query", "key", "value"), parts)})
    for i in range(depth):
        new.update({f"blocks.{i}.scale{s}": state[f"blocks.{i}.ls{s}.gamma"] for s in (1, 2)})
    model.load_state_dict(new)
    return model
