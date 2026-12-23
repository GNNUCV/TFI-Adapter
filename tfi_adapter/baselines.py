"""Task-matched comparison branches. All use the same backbone hooks as TFI."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import AdapterModel


class _Baseline(AdapterModel):
    def __init__(
        self,
        width,
        depth,
        rank,
        *,
        mode="ast",
        grid=(12, 49),
        mel_bins=80,
        seed=10,
        scaling=True,
        num_classes=None,
    ):
        super().__init__()
        if scaling is not True:
            raise ValueError("The comparison protocol uses a trainable scale at every site")
        if mode not in ("ast", "whisper") or not 0 < rank <= width:
            raise ValueError("Invalid backbone or bottleneck width")
        self.width, self.depth, self.rank = width, depth, rank
        self.mode, self.grid, self.seed, self.mel_bins = mode, grid, seed, mel_bins
        self.backbone = self.attention_site = None
        self.placement = "pfeiffer"
        self._removed, self._handles = False, []
        self.scale = nn.Parameter(torch.full((depth,), 0.1))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = nn.Linear(width, num_classes) if num_classes is not None else None
            self._build()

    def prepare_context(self, x, lengths=None):
        return None


class SPA(_Baseline):
    """Shared projections. Whisper adds an identity-initialized map per layer."""

    def _build(self):
        self.down = nn.Linear(self.width, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.core = nn.ModuleList()
        if self.mode == "whisper":
            for _ in range(self.depth):
                layer = nn.Linear(self.rank, self.rank, bias=False)
                nn.init.eye_(layer.weight)
                self.core.append(layer)

    def branch(self, u, layer_idx, context):
        z = self.down(u)
        if self.mode == "whisper":
            z = self.core[layer_idx](z)
        return self.up(z) * self.scale[layer_idx]


class LoAA(_Baseline):
    """Independent axial convolutions with GELU and a learned scalar at each site."""

    ast_rank = 36
    whisper_rank = 20

    def __init__(self, *args, axis="frequency", **kwargs):
        self.axis = axis
        super().__init__(*args, **kwargs)

    def make_attention(self):
        return type(self)(
            self.width, self.depth, self.rank, grid=self.grid, axis="time", seed=self.seed + 1
        )

    def _build(self):
        torch.random.default_generator.manual_seed(self.seed)
        if self.mode == "whisper":
            self.axis = "time"
            self.down = nn.ModuleList(
                nn.Conv1d(self.width, self.rank, 3, padding=1, bias=False)
                for _ in range(self.depth)
            )
            self.up = nn.ModuleList(
                nn.Conv1d(self.rank, self.width, 3, padding=1, bias=False)
                for _ in range(self.depth)
            )
        else:
            kernel = {"frequency": (3, 1), "time": (1, 3)}[self.axis]
            padding = tuple(k // 2 for k in kernel)
            self.down, self.up = nn.ModuleList(), nn.ModuleList()
            for _ in range(self.depth):
                self.down.append(
                    nn.Conv2d(self.width, self.rank, kernel, padding=padding, bias=False)
                )
                self.up.append(
                    nn.Conv2d(self.rank, self.width, kernel, padding=padding, bias=False)
                )
        for layer in self.up:
            nn.init.zeros_(layer.weight)

    def prepare_context(self, x, lengths=None):
        if self.mode == "whisper":
            if lengths is None:
                raise ValueError("Expected sample counts at 16 kHz")
            n = self._lengths(lengths, len(x), x.device, 1, x.shape[-1] * 160)
            timestamps = 320 * torch.arange((x.shape[-1] + 1) // 2, device=x.device)
            return (timestamps[None, :] < n[:, None]).unsqueeze(1)
        if lengths is None:
            return None
        n = self._lengths(lengths, len(x), x.device, 1, self.grid[1])
        return (torch.arange(self.grid[1], device=x.device)[None, :] < n[:, None])[:, None, None, :]

    def branch(self, u, layer_idx, context):
        down, up = self.down[layer_idx], self.up[layer_idx]

        def center(conv):
            return conv.weight.flatten(2)[:, :, 1]

        def pointwise(x):
            return F.linear(F.gelu(F.linear(x, center(down))), center(up))

        if self.mode == "whisper":
            x = u.transpose(1, 2)
            y = up(F.gelu(down(x * context)) * context).transpose(1, 2)
            out = torch.where(context.transpose(1, 2), y, pointwise(u))
        else:
            prefix, patch = u[:, :2], u[:, 2:]
            x = patch.reshape(len(u), *self.grid, self.width).permute(0, 3, 1, 2)
            if context is None:
                z = up(F.gelu(down(x)))
            else:
                z = up(F.gelu(down(x * context)) * context)
            z = z.permute(0, 2, 3, 1)
            if context is not None:
                z = torch.where(context.permute(0, 2, 3, 1), z, pointwise(patch).reshape_as(z))
            out = torch.cat((pointwise(prefix), z.reshape_as(patch)), dim=1)
        return out * self.scale[layer_idx]
