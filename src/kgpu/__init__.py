"""kgpu: run Python training code on Kaggle's free GPUs from the terminal.

This package is also shipped into every job (with protocol, metrics and ckpt), so `import kgpu` works on Kaggle:
keep its imports to the standard library and those modules.
"""

from kgpu.ckpt import Checkpointer
from kgpu.metrics import log

__version__ = "0.1.0.dev0"
__all__ = ["Checkpointer", "__version__", "log"]
