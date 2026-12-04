"""sgl-project DeepGEMM's Hopper block-32 FP8 GEMM: SGLang's sm90 path for DeepSeek's [32, 32]-block FP8 projections.

Source: sgl-deep-gemm 0.2.3.post2 (github.com/sgl-project/DeepGEMM, tag v0.2.3.post2, commit b7f3816; see NOTICE), the
version SGLang 0.5.23 ships. Kernel: deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh with SF_GRAN = 32: TMA
stages of 128 K, FP8 WGMMA per 32 K, each result promoted into FP32 registers with its activation and weight scales;
persistent over the output tiles; JIT-compiled per (N, K) by the fork's runtime. SGLang's call
(srt/layers/quantization/fp8_utils.py, deepgemm_w8a8_block_fp8_linear_with_fallback, sm90 with UE8M0 activation
scales): the activations cast per row and 32 K values with power-of-two FP32 scales, then
deep_gemm.fp8_gemm_nt((x, x_scale), (w, w_scale), out, recipe=(1, 32, 32)) with the weight scales as FP32
[ceil(N/32), K/32].

Here the activation cast is the checkpoint's TileLang act_quant (kernels.py) with FP32 scales: the same codes and
scales as SGLang's cast. The weights stay in the checkpoint layout; their UE8M0 scales are widened to FP32 once.

The fork installs as the top-level package `deep_gemm`, which the engine's upstream DeepGEMM owns, so it is loaded
from its own install directory (ARC_SGL_DEEP_GEMM_PATH, default /opt/sgl_deep_gemm) as the module `sgl_deep_gemm`.
Its ops register as torch.ops.deep_gemm (TORCH_LIBRARY); upstream DeepGEMM binds through pybind11. Both host
libraries keep their JIT runtime in symbols of the same names (see SHARED_STATE_NAMESPACES), so a fork build that
exports them is refused (shared_state_with_upstream).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from functools import cache

import torch

MODULE = "sgl_deep_gemm"

# DeepGEMM's host library keeps its JIT runtime (include root, compiler settings, kernel cache) and device runtime in
# C++17 inline variables and function-local statics of the deep_gemm and deep_jit namespaces. GCC emits those as
# STB_GNU_UNIQUE symbols, which the dynamic linker unifies process-wide even across libraries loaded RTLD_LOCAL: two
# DeepGEMM builds in one process then share one `deep_gemm::jit`, and whichever `_C.init` ran last sets the header
# tree both compile against. A build that exports none of these names (compiled with -fno-gnu-unique, linked with
# -Bsymbolic and a version script that keeps every symbol local; TORCH_LIBRARY registration needs no export) keeps
# its own runtime whatever the load order and dlopen mode.
SHARED_STATE_NAMESPACES = ("9deep_gemm", "8deep_jit")  # as they appear in mangled names
SHT_DYNSYM = 11
STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE = 1, 2, 10


def _package_dir() -> str:
    return os.path.join(os.environ.get("ARC_SGL_DEEP_GEMM_PATH", "/opt/sgl_deep_gemm"), "deep_gemm")


def exported_symbols(library_path: str) -> dict[str, int]:
    """{name: binding} of the symbols a 64-bit little-endian ELF shared library defines and exports in its dynamic
    symbol table (binding STB_GLOBAL, STB_WEAK or STB_GNU_UNIQUE; `nm -D --defined-only`)."""
    import struct

    with open(library_path, "rb") as file:
        data = file.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"{library_path} is not a 64-bit little-endian ELF file")
    (section_offset,) = struct.unpack_from("<Q", data, 0x28)
    section_size, section_count = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, section_offset + i * section_size)
                for i in range(section_count)]
    symbols = {}
    for _, kind, _, _, offset, size, link, _, _, entry_size in sections:
        if kind != SHT_DYNSYM:
            continue
        strings = sections[link][4]
        for entry in range(offset, offset + size, entry_size):
            name, info, _, section = struct.unpack_from("<IBBH", data, entry)
            if info >> 4 in (STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE) and section != 0:
                start = strings + name
                symbols[data[start:data.index(b"\0", start)].decode()] = info >> 4
    return symbols


def shared_state_with_upstream() -> str | None:
    """Why the installed fork must not load next to the engine's upstream DeepGEMM, or None. The fork is refused when
    its host library exports a deep_gemm or deep_jit symbol that upstream's also exports (GNU_UNIQUE ones are shared
    in any load order; others whenever a library is loaded RTLD_GLOBAL); None also when either is not installed."""
    import glob

    fork = glob.glob(os.path.join(_package_dir(), "_C*.so"))
    spec = importlib.util.find_spec("deep_gemm")
    upstream = glob.glob(os.path.join(spec.submodule_search_locations[0], "_C*.so")) if spec else []
    if not fork or not upstream:
        return None
    fork_symbols, upstream_symbols = exported_symbols(fork[0]), exported_symbols(upstream[0])
    shared = sorted(name for name in fork_symbols.keys() & upstream_symbols.keys()
                    if any(namespace in name for namespace in SHARED_STATE_NAMESPACES))
    if not shared:
        return None
    unique = [name for name in shared if fork_symbols[name] == STB_GNU_UNIQUE]
    return (f"the sgl-project DeepGEMM build at {fork[0]} and the engine's DeepGEMM at {upstream[0]} both export "
            f"{len(shared)} deep_gemm/deep_jit symbols ({len(unique)} of them GNU_UNIQUE, e.g. "
            f"{(unique or shared)[0]}), so one process could share a single DeepGEMM JIT runtime between them; the "
            "fork needs a build compiled with -fno-gnu-unique and linked with -Wl,-Bsymbolic and a version script "
            "that keeps its symbols local")


@cache
def library():
    """The sgl-project DeepGEMM fork, imported once as `sgl_deep_gemm`. Raises when it would share DeepGEMM's
    process-wide runtime with the engine's DeepGEMM (shared_state_with_upstream)."""
    if MODULE in sys.modules:
        return sys.modules[MODULE]
    reason = shared_state_with_upstream()
    if reason:
        raise RuntimeError(reason)
    package = _package_dir()
    spec = importlib.util.spec_from_file_location(MODULE, os.path.join(package, "__init__.py"),
                                                  submodule_search_locations=[package])
    if spec is None or spec.loader is None:
        raise ImportError(f"no sgl-project DeepGEMM package at {package}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[MODULE]
        raise
    if not hasattr(module, "fp8_gemm_nt"):
        raise ImportError("the sgl-project DeepGEMM package has no fp8_gemm_nt")
    return module


class SglBlock32Gemm:
    """One block-32 FP8 projection on sgl-project DeepGEMM: e4m3 weights [N, K] and UE8M0 block scales
    [ceil(N/32), K/32] in the checkpoint layout."""

    @staticmethod
    def supports(n: int, k: int) -> bool:
        """Shapes the fork's sm90 block-32 GEMM takes (its host check: N % 8 == 0, K % 32 == 0)."""
        return n % 8 == 0 and k % 32 == 0

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        n, k = weight.shape
        if weight.dtype != torch.float8_e4m3fn or not self.supports(n, k):
            raise ValueError("the sm90 block-32 GEMM needs e4m3 weights with N % 8 == 0 and K % 32 == 0")
        if scale.shape != ((n + 31) // 32, k // 32):
            raise ValueError(f"weight scale shape {tuple(scale.shape)} does not match weight {tuple(weight.shape)}")
        self.library = library()
        self.weight = weight.contiguous()
        # UE8M0 bytes -> FP32 powers of two (exact).
        self.weight_scale = (scale.contiguous().view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
        self.n, self.k = n, k

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        from resin_models_cuda.deepseek_v41.kernels import act_quant

        flat = value.reshape(-1, self.k)
        out = torch.empty(flat.shape[0], self.n, dtype=torch.bfloat16, device=value.device)
        if flat.shape[0]:
            quantized, scales = act_quant(flat.bfloat16(), 32, "ue8m0", torch.float32)
            self.library.fp8_gemm_nt((quantized, scales), (self.weight, self.weight_scale), out, recipe=(1, 32, 32))
        return out.view(*value.shape[:-1], self.n)
