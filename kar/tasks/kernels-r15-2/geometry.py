"""Qwen4-35B-A3B full-attention geometry and the shapes' positions, without torch: kar's task-metadata job loads
opmodel.py in a process where importing torch before numpy fails (MKL threading layer vs libgomp, kar init
k-kernels-r15-2-2), so opmodel.py imports only this."""

HEADS, KV_HEADS, DIM, BLOCK, PAGE, TOP = 16, 2, 256, 4, 128, 512


def positions_for(rows, base, spread):
    return [base + (row * 37) % spread for row in range(rows)]
