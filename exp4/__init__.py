"""Experiment 4: Effect of target function characteristics on ANN approximation."""

from exp4.config import Exp4Config, set_global_seed
from exp4.functions import TargetFunction, f2_sinc_safe, get_target_functions

__all__ = [
    "Exp4Config",
    "TargetFunction",
    "f2_sinc_safe",
    "get_target_functions",
    "set_global_seed",
]
