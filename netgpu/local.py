"""Local accelerator detection and local execution backend.

Detection order: PyTorch CUDA (e.g. an RTX 3060) -> PyTorch CPU -> NumPy CPU.
Nothing here pretends hardware exists: every field comes from a real query.
"""
from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from typing import Any

import numpy as np


def _nvidia_smi() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    fields = "index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,driver_version"
    try:
        out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 10:
            continue

        def num(v: str) -> float | None:
            try: return float(v)
            except ValueError: return None
        gpus.append({
            "index": int(parts[0]), "name": parts[1], "uuid": parts[2],
            "memory_total_bytes": int((num(parts[3]) or 0) * 1024**2),
            "memory_used_bytes": int((num(parts[4]) or 0) * 1024**2),
            "memory_free_bytes": int((num(parts[5]) or 0) * 1024**2),
            "utilization_percent": num(parts[6]), "temperature_c": num(parts[7]),
            "power_w": num(parts[8]), "driver_version": parts[9],
        })
    return gpus


@lru_cache(maxsize=1)
def _torch() -> Any:
    try:
        import torch  # noqa: F401
        return torch
    except Exception:
        return None


def detect(refresh: bool = False) -> dict[str, Any]:
    """Return what local compute is really available."""
    torch = _torch()
    smi = _nvidia_smi()
    cuda: list[dict[str, Any]] = []
    if torch is not None and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            entry = {"id": f"local:cuda:{i}", "kind": "local-cuda", "name": p.name,
                     "compute_capability": f"{p.major}.{p.minor}", "memory_total_bytes": total,
                     "memory_free_bytes": free, "cuda_version": torch.version.cuda,
                     "tensor_cores": p.major >= 7}
            match = next((g for g in smi if g["index"] == i), None)
            if match:
                entry.update({k: match[k] for k in ("uuid", "utilization_percent", "temperature_c", "power_w")})
            cuda.append(entry)
    if cuda:
        backend = "torch-cuda"
    elif torch is not None:
        backend = "torch-cpu"
    else:
        backend = "numpy-cpu"
    return {"backend": backend, "torch": getattr(torch, "__version__", None), "cuda_devices": cuda,
            "nvidia_smi_gpus": smi if not cuda else [],
            "note": None if cuda or not smi else "NVIDIA GPU visible to nvidia-smi but PyTorch CUDA is unavailable; install a CUDA build of torch to use it for fallback."}


class LocalEngine:
    """Executes NetGPU ops locally on the best detected backend."""

    def __init__(self, prefer: str = "auto"):
        info = detect()
        self.torch = _torch()
        if prefer == "cpu":
            self.backend = "torch-cpu" if self.torch is not None else "numpy-cpu"
        else:
            self.backend = info["backend"]
        self.device = "cuda:0" if self.backend == "torch-cuda" else "cpu"

    def put(self, arr: np.ndarray) -> Any:
        if self.backend.startswith("torch"):
            return self.torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
        return np.array(arr)

    def get(self, value: Any) -> np.ndarray:
        if self.backend.startswith("torch"):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def op(self, name: str, a: Any, b: Any = None) -> Any:
        t = self.backend.startswith("torch")
        if name == "add": return a + b
        if name == "sub": return a - b
        if name == "mul": return a * b
        if name == "div": return (a.double() if t and not a.is_floating_point() else a.astype(np.float64) if not t and a.dtype.kind != "f" else a) / b
        if name == "matmul": return a @ b
        if name == "relu": return self.torch.relu(a) if t else np.maximum(a, 0)
        if name == "tanh": return self.torch.tanh(a) if t else np.tanh(a)
        raise ValueError(f"unsupported local op {name}")
