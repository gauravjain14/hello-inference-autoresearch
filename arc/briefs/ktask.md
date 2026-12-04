# Task author: the reference for one kernel, $LEVER

The stack found by itself that this op is a kernel hot spot and wrote a kernel task for it. One file is missing: the
reference, the op as the engine computes it today. You write that file, and the seed below when it applies.

$CONFLICTS
The file holds:

1. `reference(*inputs)`: the engine's current op, as plain PyTorch, in the same order of inputs and the same output type.
   When the op is a method that reads tensors of its object (the site map's `self`), those come last, in that order.
   Follow the engine's own code (`ref` names it): the same precision in every step, the same rounding, the same order of
   sums where it changes the result. Do not make it faster, and do not leave anything out.
2. `from_numpy(arrays, device)`: turn recorded inputs (NumPy arrays, BF16 stored as float32, FP8 stored as its raw
   bytes in uint8: `.view(torch.float8_e4m3fn)`) into the tensors `reference` takes.
3. Only `import torch` (and `math`). The file must run alone: no engine import, no file access.

How it is checked: your file must reproduce what the engine really returned on recorded inputs, and pass a check that
rejects planted faults. If it does not, you get the failure once and try again. The shapes, inputs, tolerance and floor
of the task are written by the stack; you cannot change them.

A second file, when the engine's op runs a kernel of its own (Triton, CUDA, a library kernel): `seed.py`, next to the
reference. It is that implementation as one self-contained candidate: `kernel_fn(*inputs)` with the reference's inputs and
output, the engine's kernel source copied into the file (it may import torch, triton, numpy, math, functools, typing; no
engine import, no file access, no os or sys). Same results as the engine, not faster: it is where the search starts,
so the search begins from the kernel the engine runs today. It is checked like any candidate; if it fails, the search
starts from the reference instead. Leave it out when the op is plain PyTorch.

Commit the file(s) with the lane tool's git, then `done`. You get no gates.
