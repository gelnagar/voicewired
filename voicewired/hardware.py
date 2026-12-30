"""What to run on: the GPU if there is one, and half of the fast cores, so the laptop stays cool."""
import os
import subprocess
import sys


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def fast_cores():
    if sys.platform == "darwin":               # Apple chips have fast and slow cores
        for name in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
            if r.stdout.strip().isdigit():
                return int(r.stdout)
    return os.cpu_count() or 2


def cool_threads():
    return max(2, fast_cores() // 2)
