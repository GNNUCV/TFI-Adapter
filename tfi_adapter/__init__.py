"""TFI-Adapter and three parameter-efficient comparison methods."""

from .baselines import LoAA, SPA
from .mamba import MambAdapter
from .tfi import TFIAdapter

METHODS = {"tfi": TFIAdapter, "spa": SPA, "loaa": LoAA, "mamba": MambAdapter}
__all__ = ["TFIAdapter", "SPA", "LoAA", "MambAdapter", "METHODS"]
