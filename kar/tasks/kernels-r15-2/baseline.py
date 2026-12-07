"""Baseline: the engine's op as PyTorch (reference.py). The engine runs FlashInfer's FA2 paged decode (split-KV off,
one program per (row, KV head)) after a ~15-launch CSR build per layer; FlashInfer is not in kar's image, so that time
comes from the engine's own profile instead: attention phase 0.1087 ms per decode b1 step over 10 layers (10.9 us per
layer, kernels only; the CSR build and the gate are counted in other phases). See DESCRIPTION.md."""
from reference import reference as kernel_fn  # noqa: F401
