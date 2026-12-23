"""Independent MambAdapter comparison using the external Mamba-1 CUDA operators."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .baselines import _Baseline


def _bindings():
    # Keep this optional dependency completely outside the other three methods.
    try:
        from mamba_ssm.modules import mamba_simple
        from mamba_ssm.ops import selective_scan_interface
        import selective_scan_cuda
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            "MambAdapter needs mamba-ssm and its compiled selective_scan_cuda extension. "
            "Use the CUDA environment described in docs/experiments.md."
        ) from exc
    if (
        selective_scan_interface.selective_scan_cuda is not selective_scan_cuda
        or not callable(getattr(selective_scan_cuda, "fwd", None))
        or not callable(getattr(selective_scan_cuda, "bwd", None))
    ):
        raise RuntimeError("Missing official CUDA selective scan forward/backward bindings")
    return mamba_simple, selective_scan_interface.selective_scan_fn


def _whisper_ssm(core, z, scan):
    """Causal width-eight convolution, then the official differentiable CUDA scan.

    Use the upstream Mamba parameters without changing process-global convolution
    bindings. The optional short convolution extension only handles smaller kernels.
    """
    x, gate = core.in_proj(z).transpose(1, 2).chunk(2, dim=1)
    u = F.silu(core.conv1d(x)[..., : z.shape[1]])
    dt, b, c = core.x_proj(u.transpose(1, 2)).split(
        (core.dt_rank, core.d_state, core.d_state), dim=-1
    )
    dt = F.linear(dt, core.dt_proj.weight).transpose(1, 2)
    y = scan(
        u.contiguous(),
        dt.contiguous(),
        -core.A_log.float().exp(),
        b.transpose(1, 2).contiguous(),
        c.transpose(1, 2).contiguous(),
        core.D.float(),
        z=gate.contiguous(),
        delta_bias=core.dt_proj.bias.float(),
        delta_softplus=True,
    )
    return core.out_proj(y.transpose(1, 2))


class MambAdapter(_Baseline):
    """Shared projections, independent SSMs and scales per site and layer."""

    ast_rank = 16
    whisper_rank = 104

    def _build(self):
        simple, self._scan = _bindings()
        self._mamba = simple.Mamba
        self._fast = self.mode == "ast" and simple.causal_conv1d_fn is not None
        self.core = self._stack(1)

    def _stack(self, sites):
        torch.random.default_generator.manual_seed(self.seed)
        self.down = nn.Linear(self.width, self.rank)
        self.up = nn.Linear(self.rank, self.width)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.up.weight)
        nn.init.normal_(self.down.bias, std=0.01)
        nn.init.zeros_(self.up.bias)
        layers = nn.ModuleList()
        for _ in range(sites * self.depth):
            block = self._mamba(
                d_model=self.rank,
                d_state=16,
                expand=2,
                d_conv=4 if self.mode == "ast" else 8,
                use_fast_path=self._fast,
            )
            if self.mode == "ast":
                for name, p in block.named_parameters():
                    if name == "conv1d.bias":
                        nn.init.zeros_(p)
                    elif "weight" in name:
                        if p.ndim >= 2:
                            nn.init.xavier_uniform_(p, gain=0.02)
                        else:
                            nn.init.uniform_(p, -0.02, 0.02)
            layers.append(block)
        return layers

    def make_attention(self):
        # The two parallel sites share a single projection pair. Recreate the
        # interleaved initialization order FFN0, attention0, FFN1, attention1, ...
        with torch.random.fork_rng(devices=[]):
            layers = self._stack(2)
        self.core = layers[::2]
        return _Attention(self.down, self.up, layers[1::2])

    def branch(self, u, layer_idx, context):
        if not u.is_cuda:
            raise RuntimeError("Official MambAdapter execution requires a CUDA device")
        z = self.down(u)
        layer = self.core[layer_idx]
        h = layer(z) if self.mode == "ast" else _whisper_ssm(layer, z, self._scan)
        return self.up(h) * self.scale[layer_idx]


class _Attention(nn.Module):
    def __init__(self, down, up, layers):
        super().__init__()
        self.down, self.up, self.core = down, up, layers
        self.scale = nn.Parameter(torch.full((len(layers),), 0.1))

    def branch(self, u, layer_idx, context):
        return self.up(self.core[layer_idx](self.down(u))) * self.scale[layer_idx]
