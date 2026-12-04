"""Can we get 8 pinned H100s right now? Starts one container, prints the GPUs, exits. Costs about $1.

modal run infra/gpu_probe.py
"""
import subprocess
import time

import modal

app = modal.App("arc-gpu-probe")
T0 = time.time()


@app.function(gpu="H100!:8", timeout=300, image=modal.Image.debian_slim())
def probe() -> str:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout
    host = subprocess.run(["bash", "-c", "nproc; free -g | head -2"], capture_output=True, text=True).stdout
    return out + host


@app.local_entrypoint()
def main():
    t = time.time()
    print(probe.remote())
    print(f"scheduled+ran in {time.time() - t:.0f}s")
