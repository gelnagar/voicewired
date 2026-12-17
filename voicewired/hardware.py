"""Look at the chip and memory, and pick settings that keep the laptop cool."""
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass

MODEL_GB = 3.2   # Voxtral Mini 3B Q4_K_M plus its audio projector, on disk and in memory


@dataclass
class Hardware:
    system: str            # Darwin, Linux, Windows
    machine: str           # arm64, x86_64, ...
    chip: str
    cores: int             # performance cores where known, else all cores
    ram_gb: float
    nvidia: bool = False


@dataclass
class Profile:
    threads: int
    gpu_layers: int
    notes: list


def _run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def detect():
    system, machine = platform.system(), platform.machine()
    cores, ram, chip = os.cpu_count() or 2, 0.0, platform.processor() or machine
    if system == "Darwin":
        chip = _run("sysctl", "-n", "machdep.cpu.brand_string") or chip
        cores = int(_run("sysctl", "-n", "hw.perflevel0.physicalcpu")
                    or _run("sysctl", "-n", "hw.physicalcpu") or cores)
        ram = int(_run("sysctl", "-n", "hw.memsize") or 0) / 2**30
    elif system == "Linux":
        try:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    chip = line.split(":", 1)[1].strip()
                    break
        except (OSError, ValueError):
            pass
    return Hardware(system, machine, chip, cores, round(ram, 1),
                    nvidia=shutil.which("nvidia-smi") is not None)


def profile(hw):
    """Settings for llama-server. Half the fast cores, so the fans stay quiet."""
    notes = []
    threads = max(2, hw.cores // 2)
    if hw.system == "Darwin" and hw.machine == "arm64":
        gpu_layers = 99
        notes.append("Apple Silicon: the model runs on the built-in GPU (Metal).")
    elif hw.nvidia:
        gpu_layers = 99
        notes.append("NVIDIA GPU found: the model runs on it.")
    else:
        gpu_layers = 0
        notes.append("No supported GPU found: the model runs on the CPU and will be slow.")
    if hw.ram_gb and hw.ram_gb < MODEL_GB + 3:
        notes.append(f"Only {hw.ram_gb} GB of memory: the model needs about {MODEL_GB} GB, "
                     "so close other apps first.")
    return Profile(threads, gpu_layers, notes)
