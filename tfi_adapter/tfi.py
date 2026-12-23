"""Time-frequency interaction in a shared low-rank bottleneck."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import AdapterModel


class TFIAdapter(AdapterModel):
    """F + T + S. A standalone branch returns the additive residual only."""

    def __init__(
        self,
        width: int = 768,
        depth: int = 12,
        rank: int | None = None,
        *,
        mode: str = "ast",
        grid: tuple[int, int] = (12, 49),
        prefix: int = 2,
        mel_bins: int = 80,
        scaling: bool = True,
        seed: int = 10,
        num_classes: int | None = None,
    ):
        super().__init__()
        if mode not in ("ast", "whisper"):
            raise ValueError("mode must be 'ast' or 'whisper'")
        speech = mode == "whisper"
        if rank is None:
            rank = 248 if speech else 16
        if scaling is not True:
            raise ValueError("The release protocol uses a trainable scale at every site")
        if min(width, depth, rank) < 1 or rank > width:
            raise ValueError("Expected positive dimensions and rank <= width")
        if num_classes is not None and (speech or num_classes < 1):
            raise ValueError("A classification head is only supported for AST")
        if not speech and (len(grid) != 2 or min(grid) < 1 or prefix < 0):
            raise ValueError("Invalid time-frequency grid or prefix length")
        rows = mel_bins if speech else grid[0]
        if rows < 2:
            raise ValueError("Cross-frequency context requires at least two bands")
        self.mode, self.width, self.depth, self.rank = mode, width, depth, rank
        self.grid, self.prefix, self.mel_bins = tuple(grid), prefix, mel_bins
        self.seed = seed
        self.backbone = None
        self.attention_site = None
        self.placement = "pfeiffer"
        self._handles = []
        self._removed = False

        # Reproduce the reference initialization without advancing the CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = nn.Linear(width, num_classes) if num_classes is not None else None
            self.down = nn.Linear(width, rank, bias=False)
            self.up = nn.Linear(rank, width, bias=False)
            nn.init.zeros_(self.up.weight)
            self.core = nn.ModuleList()
            if speech:
                for _ in range(depth):
                    layer = nn.Linear(rank, rank, bias=False)
                    nn.init.eye_(layer.weight)
                    self.core.append(layer)

        self.gate = nn.Parameter(torch.zeros(depth, rank))  # F: layer-specific channel gates
        self.theta = nn.Parameter(torch.zeros(3, rank))  # T: past, future; S: other bands
        self.scale = nn.Parameter(torch.full((depth,), 0.1))
        self.register_buffer("table", self._dct(rows, rank, speech), persistent=False)

    @staticmethod
    def _dct(rows, rank, speech):
        """Fixed DCT-II basis. Preserve the rounding order of each experiment."""
        k = torch.arange(rank) % min(rows, 4)
        t = torch.arange(rows, dtype=torch.float64)[:, None] + 0.5
        table = torch.cos(t * (math.pi / rows) * k)
        if speech:
            table = table * torch.where(k > 0, math.sqrt(2.0), 1.0)
        else:
            table[:, k > 0] *= math.sqrt(2.0)
        return table.float()

    @staticmethod
    def _mel_weights(mel):
        # Align Mel energy with encoder steps using a 5-frame, stride-2 window.
        energy = ((mel - mel.amax((1, 2), keepdim=True)) * (4 * math.log(10))).exp()
        energy = (energy - energy[:, :, -1:]).clamp_min(0)
        power = F.avg_pool1d(energy, 5, 2, 2).transpose(1, 2)
        mass = power.sum(-1, keepdim=True)
        return power / mass.clamp_min(1e-25), mass

    def prepare_context(self, x, lengths=None):
        """Prepare masks and spectral features once per batch, shared across depth."""
        batch, device = x.size(0), x.device
        if self.mode == "ast":
            freq, steps = self.grid
            if lengths is None:
                n = torch.full((batch,), steps, dtype=torch.long, device=device)
            else:
                n = self._lengths(lengths, batch, device, 1, steps)
            mask = (torch.arange(steps, device=device) < n[:, None])[:, None, :, None]
            count = n.float()[:, None, None, None]
            # Prefix tokens receive the mean code over valid spectral patches.
            bias = (self.table[None, :, None, :] * mask).flatten(1, 2)
            if self.prefix:
                avg = bias.sum(1, keepdim=True) / (count.view(-1, 1, 1) * freq)
                bias = torch.cat((avg.expand(-1, self.prefix, -1), bias), dim=1)
            return mask, count, bias, None

        if x.ndim != 3 or x.size(1) != self.mel_bins or x.size(2) < 1:
            raise ValueError("Expected log-Mel features [batch, mel_bins, frames]")
        if lengths is None:
            raise ValueError("Whisper needs lengths in audio samples at 16 kHz")
        n = self._lengths(lengths, batch, device, 0, 160 * x.size(2))
        with torch.autocast(device_type=device.type, enabled=False):
            mel = x.float()
            p, mass = self._mel_weights(mel)
            step = torch.arange(p.size(1), device=device)
            mask = (step * 320 < n[:, None]).unsqueeze(-1)
            count = mask.sum(1, keepdim=True).clamp_min(1)
            bias = (p @ self.table) * (mask & (mass > 0))
            # Preserve both reference gradient paths for differentiable log-Mel inputs.
            if torch.is_grad_enabled() and mel.requires_grad:
                p, _ = self._mel_weights(mel)
            # Center each Mel band over valid time, then aggregate all other bands.
            a = F.avg_pool1d(mel - mel[:, :, -1:], 5, 2, 2).transpose(1, 2)
            v = (a - (a * mask).sum(1, keepdim=True) / count) * mask
            others = (v.sum(-1, keepdim=True) - v) / (self.mel_bins - 1)
            sync = ((p * others) @ self.table) * mask
        return mask, count, bias, sync

    def _interaction(self, z, mask, count, sync):
        """Return the gated correction z * tanh(T + S) on valid tokens."""
        # Roll channels only. Zero-pad time boundaries without wraparound.
        mean = (z * mask).sum(-2, keepdim=True) / count
        v = ((z - mean) * mask).roll(-4, dims=-1)
        if sync is None:  # AST has an explicit [batch, frequency, time, rank] grid.
            sync = (v.sum(1, keepdim=True) - v) / (self.grid[0] - 1)
        padded = F.pad(v, (0, 0, 1, 1))
        left, right = padded[..., :-2, :], padded[..., 2:, :]
        a, b, c = self.theta.unbind(0)
        return z * torch.tanh(a * left + b * right + c * sync) * mask

    def branch(self, u, layer_idx, context):
        """Map normalized [batch, tokens, width] inputs to an additive residual."""
        if not isinstance(layer_idx, int) or not 0 <= layer_idx < self.depth:
            raise IndexError("layer_idx must be in [0, depth)")
        if u.ndim != 3 or u.size(-1) != self.width:
            raise ValueError("Expected normalized tokens [batch, tokens, width]")
        mask, count, bias, sync = context
        if u.shape[:2] != bias.shape[:2] or u.device != bias.device:
            raise ValueError("Token grid, batch size or device does not match the context")
        z = self.down(u)
        if self.mode == "whisper":
            z = self.core[layer_idx](z)
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            if self.mode == "ast":
                patch = z[:, self.prefix :].reshape(len(u), *self.grid, self.rank)
                extra = self._interaction(patch, mask, count, None).flatten(1, 2)
                extra = F.pad(extra, (0, 0, self.prefix, 0))
                z = z + torch.tanh(8 * self.gate[layer_idx]) * bias + extra
            else:
                # Keep the evaluation order used in the Whisper training code.
                biased = z + torch.tanh(8 * self.gate[layer_idx]) * bias
                z = biased + self._interaction(z, mask, count, sync)
        delta = self.up(z)
        return delta * self.scale[layer_idx]
