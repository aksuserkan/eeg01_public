"""Ortam sürümleri -> reports/env.txt, donanım -> reports/hardware.txt."""
from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import docs_root, load_config  # noqa: E402

PKGS = ["numpy", "scipy", "pandas", "scikit-learn", "statsmodels", "PyWavelets", "ts2vg", "matplotlib",
        "pillow", "PyYAML", "requests", "pytest", "torch", "torchvision"]


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    out = docs_root(load_config()) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    env = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}"]
    env += [f"{p}=={metadata.version(p)}" for p in PKGS]
    try:
        import torch
        env += [f"torch.cuda.is_available={torch.cuda.is_available()}", f"torch.version.cuda={torch.version.cuda}",
                f"cudnn={torch.backends.cudnn.version()}"]
    except Exception as e:  # noqa: BLE001
        env.append(f"torch import failed: {e}")
    (out / "env.txt").write_text("\n".join(env) + "\n")
    hw = ["# CPU", sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core|MHz|L3'"),
          "# RAM", sh("free -h | head -2"), "# GPU", sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
          "# Kernel", platform.release()]
    (out / "hardware.txt").write_text("\n".join(hw) + "\n")
    print((out / "env.txt").read_text(), (out / "hardware.txt").read_text())


if __name__ == "__main__":
    main()
