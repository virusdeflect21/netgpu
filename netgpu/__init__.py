"""NetGPU: a small authenticated remote tensor-compute client.

This package does not create a local CUDA device or register a PyTorch backend.
RemoteTensor operations execute on the server and return handles until data is
explicitly fetched with ``.numpy()`` or ``.cpu()``.
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from .transport import ConnectionInfo, NetGPUConnectionError, NetGPUError, RemoteError, request

__version__ = "0.2.0"
_client: "Client | None" = None
_config: dict[str, Any] = {}
_lock = threading.RLock()


class Client:
    def __init__(self, connection: ConnectionInfo, timeout: float = 30.0):
        self.connection = connection
        self.timeout = timeout
        self.session_id = uuid.uuid4().hex
        self._seq_lock = threading.Lock()

    def call(self, op: str, **params: Any) -> Any:
        payload = {"request_id": str(uuid.uuid4()), "session_id": self.session_id, "op": op, **params}
        return request(self.connection, payload, timeout=self.timeout)

    def devices(self) -> list[dict[str, Any]]:
        return self.call("devices")["devices"]

    def tensor_from(self, value: Any, *, device: int = 0) -> "RemoteTensor":
        arr = np.asarray(value)
        if arr.dtype.hasobject or arr.dtype.kind not in "biuf":
            raise TypeError("Only non-object bool, integer, and floating-point arrays are supported")
        bio = io.BytesIO()
        np.save(bio, arr, allow_pickle=False)
        result = self.call("tensor.create", device=device, data=base64.b64encode(bio.getvalue()).decode("ascii"))
        return RemoteTensor(self, result["handle"], tuple(result["shape"]), result["dtype"], device)

    def tensor_zeros(self, shape: tuple[int, ...], *, dtype: str = "float32", device: int = 0) -> "RemoteTensor":
        result = self.call("tensor.zeros", device=device, shape=list(shape), dtype=dtype)
        return RemoteTensor(self, result["handle"], tuple(result["shape"]), result["dtype"], device)

    def close(self) -> None:
        try:
            self.call("session.close")
        finally:
            self.connection = self.connection


@dataclass
class RemoteTensor:
    """A persistent server-side tensor. Operators return remote handles."""
    _client: Client
    handle: str
    shape: tuple[int, ...]
    dtype: str
    device_index: int = 0

    @property
    def device(self) -> str:
        return f"netgpu:{self.device_index}"

    def _binary(self, other: Any, op: str) -> "RemoteTensor":
        if isinstance(other, RemoteTensor):
            if other._client is not self._client:
                raise ValueError("Remote tensors must belong to the same connection")
            params = {"a": self.handle, "b": other.handle, "device": self.device_index}
        else:
            params = {"a": self.handle, "scalar": _json_scalar(other), "device": self.device_index}
        result = self._client.call(f"tensor.{op}", **params)
        return _tensor_from_result(self._client, result, self.device_index)

    def __add__(self, other: Any) -> "RemoteTensor": return self._binary(other, "add")
    def __radd__(self, other: Any) -> "RemoteTensor": return self.__add__(other)
    def __sub__(self, other: Any) -> "RemoteTensor": return self._binary(other, "sub")
    def __mul__(self, other: Any) -> "RemoteTensor": return self._binary(other, "mul")
    def __rmul__(self, other: Any) -> "RemoteTensor": return self.__mul__(other)
    def __truediv__(self, other: Any) -> "RemoteTensor": return self._binary(other, "div")
    def __matmul__(self, other: Any) -> "RemoteTensor": return self._binary(other, "matmul")

    def _unary(self, op: str) -> "RemoteTensor":
        result = self._client.call(f"tensor.{op}", a=self.handle, device=self.device_index)
        return _tensor_from_result(self._client, result, self.device_index)

    def relu(self) -> "RemoteTensor": return self._unary("relu")
    def tanh(self) -> "RemoteTensor": return self._unary("tanh")

    def numpy(self) -> np.ndarray:
        result = self._client.call("tensor.get", handle=self.handle)
        raw = base64.b64decode(result["data"], validate=True)
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        arr.flags.writeable = False
        return arr

    def cpu(self) -> np.ndarray:
        """Explicitly fetch tensor contents as a local NumPy array."""
        return self.numpy()

    def item(self) -> Any:
        return self.numpy().item()

    def release(self) -> None:
        self._client.call("tensor.release", handle=self.handle)

    def __repr__(self) -> str:
        return f"RemoteTensor(shape={self.shape}, dtype={self.dtype!r}, device={self.device!r}, handle={self.handle[:8]}…)"


def _json_scalar(value: Any) -> int | float | bool:
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, bool): return value
    if isinstance(value, int): return value
    if isinstance(value, float) and np.isfinite(value): return value
    raise TypeError("Tensor scalar operands must be finite real numbers")


def _tensor_from_result(client: Client, result: dict[str, Any], device: int) -> RemoteTensor:
    return RemoteTensor(client, result["handle"], tuple(result["shape"]), result["dtype"], device)


def connect(connection_string: str, *, timeout: float = 30.0) -> Client:
    """Connect using a NetGPU connection string and verify the pinned TLS cert."""
    global _client
    connection = ConnectionInfo.parse(connection_string)
    instance = Client(connection, timeout=timeout)
    # Fail early on wrong token, bad TLS pin, or unavailable endpoint.
    instance.call("devices")
    with _lock: _client = instance
    return instance


def disconnect() -> None:
    global _client
    with _lock:
        old, _client = _client, None
    if old is not None:
        try: old.close()
        except NetGPUError: pass


def _require_client() -> Client:
    if _client is None:
        raise NetGPUError("Not connected. Call netgpu.connect(connection_string) first.")
    return _client


def list_devices() -> list[dict[str, Any]]:
    return _require_client().devices()


def tensor(data: Any, *, device: int = 0) -> RemoteTensor:
    return _require_client().tensor_from(data, device=device)


def zeros(shape: tuple[int, ...], *, dtype: str = "float32", device: int = 0) -> RemoteTensor:
    return _require_client().tensor_zeros(shape, dtype=dtype, device=device)


def configure(**kwargs: Any) -> dict[str, Any]:
    """Store client preferences; no transparent failover is implied."""
    supported = {"mode", "local_device", "remote_device", "failover", "local_cache_gb", "ram_cache_gb", "checkpoint_interval", "reconnect"}
    unknown = set(kwargs) - supported
    if unknown: raise TypeError(f"Unknown configuration option(s): {', '.join(sorted(unknown))}")
    _config.update(kwargs)
    return dict(_config)


def status() -> dict[str, Any]:
    client = _require_client()
    return {"connected": True, "devices": client.devices(), "configuration": dict(_config)}


class _CudaInfo:
    """Small remote hardware-information facade; not a torch.cuda replacement."""
    def _devices(self) -> list[dict[str, Any]]:
        return [d for d in list_devices() if d.get("backend") in ("torch-cuda", "nvidia-smi-inventory-only")]
    def device_count(self) -> int: return len(self._devices())
    def get_device_name(self, index: int = 0) -> str: return self._devices()[index]["name"]
    def get_device_properties(self, index: int = 0) -> dict[str, Any]: return self._devices()[index]
    def mem_get_info(self, index: int = 0) -> tuple[int, int]:
        d = self._devices()[index]
        return int(d["memory_free_bytes"]), int(d["memory_total_bytes"])

cuda = _CudaInfo()

def local_devices() -> dict[str, Any]:
    """Auto-detect local compute (CUDA GPU via PyTorch, else CPU) used for fallback."""
    from .local import detect
    return detect()


def hybrid(connection_string: str | None = None, *, mode: str = "local_fallback", **kwargs: Any):
    """Open a hybrid session with best-effort local replay for supported expressions."""
    from .hybrid import HybridSession
    connection_string = connection_string or os.environ.get("NETGPU_CONNECTION_STRING")
    mode = os.environ.get("NETGPU_MODE", mode) if mode == "local_fallback" else mode
    return HybridSession(connection_string, mode=mode, **kwargs)


# Public exception types.
__all__ = ["connect", "disconnect", "list_devices", "tensor", "zeros", "configure", "status", "serve", "cuda", "local_devices", "hybrid", "Client", "RemoteTensor", "NetGPUError", "NetGPUConnectionError", "RemoteError"]


def serve(**kwargs: Any) -> None:
    """Start a TLS-protected server. See ``netgpu serve --help`` for setup."""
    from .server import serve as _serve
    return _serve(**kwargs)
