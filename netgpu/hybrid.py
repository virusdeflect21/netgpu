"""Best-effort hybrid execution with limited local expression replay.

Each HybridTensor retains source data and supported operation lineage in client
memory. After a transport failure, supported expressions can be recomputed on a
local CUDA, PyTorch CPU, or NumPy CPU backend. This is not checkpointing or
arbitrary training recovery; validate numerical behavior and resource use.
New work may use the remote server again after reconnection, while local results
remain local until the expression is materialized remotely again.

Modes:
  remote_max     - remote only; retry, then raise instead of falling back locally.
  local_fallback - remote first; on failure use local backend.
  local_only     - never touch the network.
  auto           - like local_fallback, but runs tiny ops locally to save round trips.
"""
from __future__ import annotations

import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .local import LocalEngine
from .transport import NetGPUConnectionError

MODES = ("remote_max", "local_fallback", "local_only", "auto")
SMALL_OP_ELEMENTS = 4096  # auto mode: below this a network round trip costs more than compute


@dataclass
class Health:
    state: str = "disconnected"  # connected | degraded | disconnected | local
    failures: int = 0
    last_ok: float | None = None
    last_error: str | None = None
    latency_ms: float | None = None
    reconnects: int = 0
    fallbacks: int = 0
    history: list = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__); d["history"] = self.history[-20:]; return d


class HybridSession:
    def __init__(self, connection_string: str | None = None, *, mode: str = "local_fallback",
                 max_retries: int = 4, base_delay: float = 0.25, max_delay: float = 8.0,
                 timeout: float = 30.0, connector: Callable[[str], Any] | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.connection_string = connection_string
        self.max_retries, self.base_delay, self.max_delay = max_retries, base_delay, max_delay
        self.timeout = timeout
        self._connector = connector
        self.local = LocalEngine()
        self.health = Health(state="local" if mode == "local_only" else "disconnected")
        self.client: Any = None
        self._lock = threading.RLock()
        if connection_string and mode != "local_only":
            try: self._connect()
            except NetGPUConnectionError as exc:
                if mode == "remote_max": raise
                self._note_failure(exc)

    # ---- connection management -------------------------------------------------
    def _connect(self) -> None:
        from . import Client
        from .transport import ConnectionInfo
        start = time.perf_counter()
        if self._connector:
            client = self._connector(self.connection_string)
        else:
            client = Client(ConnectionInfo.parse(self.connection_string), timeout=self.timeout)
            client.call("devices")
        self.client = client
        self.health.latency_ms = (time.perf_counter() - start) * 1000
        self.health.state, self.health.failures = "connected", 0
        self.health.last_ok = time.time(); self.health.last_error = None
        self.health.history.append((time.time(), "connected"))

    def _note_failure(self, exc: Exception) -> None:
        self.health.failures += 1
        self.health.last_error = str(exc)
        self.health.state = "disconnected"
        self.health.history.append((time.time(), f"failure: {exc}"))
        self.client = None

    def reconnect(self) -> bool:
        if self.mode == "local_only" or not self.connection_string:
            return False
        for attempt in range(self.max_retries):
            try:
                self._connect(); self.health.reconnects += 1; return True
            except NetGPUConnectionError as exc:
                self._note_failure(exc)
                delay = min(self.max_delay, self.base_delay * 2 ** attempt) * (0.5 + random.random() / 2)
                time.sleep(delay)
        return False

    def set_mode(self, mode: str) -> None:
        if mode not in MODES: raise ValueError(f"mode must be one of {MODES}")
        with self._lock: self.mode = mode

    def _remote(self, fn: Callable[[], Any]) -> Any:
        """Run fn against the remote server with retries; returns None if unavailable."""
        if self.mode == "local_only":
            return None
        attempts = self.max_retries if self.mode == "remote_max" else 1
        for _ in range(max(1, attempts)):
            if self.client is None and not self.reconnect_once():
                continue
            try:
                start = time.perf_counter()
                out = fn()
                self.health.latency_ms = (time.perf_counter() - start) * 1000
                self.health.last_ok = time.time()
                return out
            except NetGPUConnectionError as exc:
                self._note_failure(exc)
        if self.mode == "remote_max":
            raise NetGPUConnectionError(f"remote GPU unreachable after {attempts} attempts; execution suspended "
                                        f"(state preserved locally): {self.health.last_error}")
        self.health.fallbacks += 1
        return None

    def reconnect_once(self) -> bool:
        if not self.connection_string: return False
        try: self._connect(); return True
        except NetGPUConnectionError as exc: self._note_failure(exc); return False

    # ---- tensors ---------------------------------------------------------------
    def tensor(self, data: Any) -> "HybridTensor":
        arr = np.asarray(data)
        if arr.dtype.hasobject or arr.dtype.kind not in "biuf":
            raise TypeError("Only bool, integer and floating-point arrays are supported")
        return HybridTensor(self, ("data", np.array(arr, copy=True)), arr.shape, str(arr.dtype))

    def status(self) -> dict[str, Any]:
        return {"mode": self.mode, "local_backend": self.local.backend, "health": self.health.as_dict()}


class HybridTensor:
    def __init__(self, session: HybridSession, lineage: tuple, shape: tuple, dtype: str):
        self.s = session
        self.lineage = lineage          # ("data", ndarray) | (op, parent, other)
        self.shape, self.dtype = tuple(shape), dtype
        self.id = uuid.uuid4().hex
        self._remote: Any = None        # RemoteTensor handle
        self._remote_client: Any = None
        self._local: Any = None         # local backend tensor
        self.where: str | None = None

    # materialisation
    def _remote_handle(self) -> Any:
        if self._remote is not None and self._remote_client is self.s.client:
            return self._remote
        self._remote = None
        kind = self.lineage[0]
        client = self.s.client
        if kind == "data":
            self._remote = client.tensor_from(self.lineage[1])
        else:
            op, a, b = self.lineage
            ra = a._remote_handle()
            if b is None: self._remote = ra._unary(op)
            elif isinstance(b, HybridTensor): self._remote = ra._binary(b._remote_handle(), op)
            else: self._remote = ra._binary(b, op)
        self._remote_client = client
        self.where = "remote"
        return self._remote

    def _local_value(self) -> Any:
        if self._local is not None: return self._local
        kind = self.lineage[0]
        if kind == "data":
            self._local = self.s.local.put(self.lineage[1])
        else:
            op, a, b = self.lineage
            other = b._local_value() if isinstance(b, HybridTensor) else b
            self._local = self.s.local.op(op, a._local_value(), other)
        self.where = f"local:{self.s.local.backend}"
        return self._local

    def _derive(self, op: str, other: Any, shape: tuple, dtype: str) -> "HybridTensor":
        out = HybridTensor(self.s, (op, self, other), shape, dtype)
        small = int(np.prod(shape or (1,))) < SMALL_OP_ELEMENTS
        if self.s.mode == "auto" and small or self.s.mode == "local_only":
            out._local_value(); return out
        if self.s._remote(out._remote_handle) is None:
            out._local_value()
        return out

    def _bin(self, other: Any, op: str) -> "HybridTensor":
        oshape = other.shape if isinstance(other, HybridTensor) else ()
        odtype = other.dtype if isinstance(other, HybridTensor) else np.asarray(other).dtype
        if op == "matmul":
            if len(self.shape) != 2 or len(oshape) != 2 or self.shape[1] != oshape[0]:
                raise ValueError("matmul requires compatible rank-2 matrices")
            shape = (self.shape[0], oshape[1])
        else:
            shape = np.broadcast_shapes(self.shape, oshape)
        dtype = "float64" if op == "div" else str(np.result_type(self.dtype, odtype))
        return self._derive(op, other, shape, dtype)

    def __add__(self, o): return self._bin(o, "add")
    __radd__ = __add__
    def __sub__(self, o): return self._bin(o, "sub")
    def __mul__(self, o): return self._bin(o, "mul")
    __rmul__ = __mul__
    def __truediv__(self, o): return self._bin(o, "div")
    def __matmul__(self, o): return self._bin(o, "matmul")
    def relu(self): return self._derive("relu", None, self.shape, self.dtype)
    def tanh(self): return self._derive("tanh", None, self.shape, "float64" if np.dtype(self.dtype).kind != "f" else self.dtype)

    def numpy(self) -> np.ndarray:
        if self._local is None and self.s.mode != "local_only":
            got = self.s._remote(lambda: self._remote_handle().numpy())
            if got is not None: return got
        return self.s.local.get(self._local_value())
    cpu = numpy

    def __repr__(self) -> str:
        return f"HybridTensor(shape={self.shape}, dtype={self.dtype!r}, where={self.where!r})"
