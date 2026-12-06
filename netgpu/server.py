"""Authenticated NetGPU HTTPS server. No shell, pickle, or arbitrary code endpoints."""
from __future__ import annotations
import base64
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import numpy as np

MAX_REQUEST_BYTES = 64 * 1024 * 1024
MAX_TENSOR_BYTES = 32 * 1024 * 1024
MAX_SESSION_TENSOR_BYTES = 1024 * 1024 * 1024
MAX_REPLAY_CACHE_BYTES = 8 * 1024 * 1024
MAX_CACHED_RESULT_BYTES = 128 * 1024
ALLOWED_DTYPES = {"bool", "int8", "int16", "int32", "int64", "uint8", "float16", "float32", "float64"}


def _load_array(encoded: str) -> np.ndarray:
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_TENSOR_BYTES: raise ValueError("tensor too large")
        value = np.load(io.BytesIO(raw), allow_pickle=False)
        if not isinstance(value, np.ndarray) or value.dtype.hasobject or value.dtype.name not in ALLOWED_DTYPES:
            raise ValueError("unsupported tensor dtype")
        if value.nbytes > MAX_TENSOR_BYTES: raise ValueError("tensor too large")
        if value.ndim > 16: raise ValueError("tensor rank exceeds limit")
        return value
    except Exception as exc:
        raise ValueError("invalid safe tensor payload") from exc


def _array_bytes(value: Any) -> str:
    if hasattr(value, "detach"):
        value = value.detach().to("cpu").numpy()
    arr = np.asarray(value)
    if arr.dtype.hasobject or arr.dtype.name not in ALLOWED_DTYPES or arr.nbytes > MAX_TENSOR_BYTES:
        raise ValueError("unsupported result dtype or tensor size")
    bio = io.BytesIO(); np.save(bio, arr, allow_pickle=False)
    return base64.b64encode(bio.getvalue()).decode("ascii")


class ComputeEngine:
    def __init__(self, max_tensor_bytes: int = MAX_TENSOR_BYTES):
        self.max_tensor_bytes = max_tensor_bytes
        self._lock = threading.RLock()
        self._tensors: dict[str, Any] = {}
        self._tensor_sessions: dict[str, str] = {}
        self._tensor_sizes: dict[str, int] = {}
        self._device_types: dict[str, int] = {}
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_bytes = 0
        try:
            import torch
            self.torch = torch
            self.use_cuda = bool(torch.cuda.is_available())
            if self.use_cuda:
                self._device_types = {str(i): i for i in range(torch.cuda.device_count())}
        except Exception:
            self.torch = None; self.use_cuda = False
        self._cpu_only = not self.use_cuda

    def devices(self) -> list[dict[str, Any]]:
        if self.use_cuda:
            utilization = _query_gpu_utilization()
            out = []
            for i in range(self.torch.cuda.device_count()):
                p = self.torch.cuda.get_device_properties(i)
                free, total = self.torch.cuda.mem_get_info(i)
                item = {"index": i, "name": p.name, "memory_total_bytes": int(total), "memory_free_bytes": int(free), "memory_used_bytes": int(total-free), "compute_capability": f"{p.major}.{p.minor}", "multiprocessors": p.multi_processor_count, "backend": "torch-cuda", "precisions": _torch_precisions(self.torch, p)}
                if i in utilization: item["utilization_percent"] = utilization[i]
                out.append(item)
            return out
        nvidia = shutil.which("nvidia-smi")
        if nvidia:
            try:
                proc = subprocess.run([nvidia, "--query-gpu=index,name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
                found = []
                for line in proc.stdout.splitlines():
                    fields = [x.strip() for x in line.split(",")]
                    if len(fields) != 5: continue
                    idx, name, total, free, util = fields
                    found.append({"index": int(idx), "name": name, "memory_total_bytes": int(float(total)*1024**2), "memory_free_bytes": int(float(free)*1024**2), "memory_used_bytes": int((float(total)-float(free))*1024**2), "utilization_percent": float(util), "compute_capability": None, "backend": "nvidia-smi-inventory-only", "precisions": []})
                if found: return found
            except Exception: pass
        return [{"index": 0, "name": "CPU protocol-test backend (no CUDA GPU detected)", "memory_total_bytes": 0, "memory_free_bytes": 0, "memory_used_bytes": 0, "compute_capability": None, "backend": "numpy-cpu-fallback", "precisions": []}]

    def handle(self, payload: dict) -> dict:
        rid = payload.get("request_id")
        if not isinstance(rid, str) or len(rid) > 80: raise ValueError("request_id is required")
        session = payload.get("session_id")
        if not isinstance(session, str) or len(session) != 32: raise ValueError("valid session_id is required")
        cache_key = session + ":" + rid
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]
            op = payload.get("op")
            if op == "devices": result = {"devices": self.devices()}
            elif op == "session.close":
                for handle in [h for h, owner in self._tensor_sessions.items() if owner == session]:
                    self._tensors.pop(handle, None); self._tensor_sessions.pop(handle, None); self._tensor_sizes.pop(handle, None)
                for key in [key for key in self._cache if key.startswith(session + ":")]:
                    evicted = self._cache.pop(key)
                    self._cache_bytes -= len(json.dumps(evicted, separators=(",", ":")).encode())
                result = {"closed": True}
            else: result = self._tensor_op(op, payload, session)
            cached_size = 0 if op == "tensor.get" else len(json.dumps(result, separators=(",", ":")).encode())
            if cached_size <= MAX_CACHED_RESULT_BYTES and self._cache_bytes + cached_size <= MAX_REPLAY_CACHE_BYTES:
                self._cache[cache_key] = result
                self._cache_bytes += cached_size
            while len(self._cache) > 4096 or self._cache_bytes > MAX_REPLAY_CACHE_BYTES:
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= len(json.dumps(evicted, separators=(",", ":")).encode())
            return result

    def _tensor_op(self, op: str, p: dict, session: str) -> dict:
        if op == "tensor.create":
            arr = _load_array(p.get("data", "")); device = self._check_device(p.get("device", 0))
            value = self._to_backend(arr, device)
            return self._store(value, session)
        if op == "tensor.zeros":
            shape = p.get("shape")
            if not isinstance(shape, list) or not shape or len(shape) > 16 or any(type(x) is not int or x < 0 or x > 1_000_000 for x in shape): raise ValueError("invalid shape")
            dtype = p.get("dtype", "float32")
            if dtype not in ALLOWED_DTYPES: raise ValueError("unsupported dtype")
            device = self._check_device(p.get("device", 0))
            elements = 1
            for dimension in shape:
                elements *= dimension
                if elements * np.dtype(dtype).itemsize > self.max_tensor_bytes: raise ValueError("tensor exceeds memory limit")
            if self.use_cuda:
                dt = getattr(self.torch, dtype)
                return self._store(self.torch.zeros(shape, dtype=dt, device=f"cuda:{device}"), session)
            return self._store(np.zeros(shape, dtype=dtype), session)
        if op == "tensor.release":
            handle = self._valid_handle(p.get("handle"))
            if self._tensor_sessions.get(handle) == session:
                self._tensors.pop(handle, None); self._tensor_sessions.pop(handle, None); self._tensor_sizes.pop(handle, None)
            return {"released": True}
        if op == "tensor.get":
            value = self._get(p.get("handle"), session)
            return {"data": _array_bytes(value)}
        if not isinstance(op, str) or not op.startswith("tensor."): raise ValueError("unsupported operation")
        name = op[7:]
        a = self._get(p.get("a"), session)
        if name in {"add", "sub", "mul", "div", "matmul"}:
            if "b" in p:
                b = self._get(p["b"], session)
            else:
                scalar = p.get("scalar")
                if type(scalar) not in (bool, int, float): raise ValueError("invalid scalar")
                b = scalar
            shape_a = tuple(a.shape)
            shape_b = tuple(b.shape) if hasattr(b, "shape") else ()
            dtype_a = np.dtype(str(a.dtype).replace("torch.", ""))
            dtype_b = np.dtype(str(b.dtype).replace("torch.", "")) if hasattr(b, "dtype") else np.asarray(b).dtype
            if name == "matmul":
                if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[1] != shape_b[0]:
                    raise ValueError("matmul currently requires compatible rank-2 matrices")
                output_shape = (shape_a[0], shape_b[1])
                output_dtype = np.result_type(dtype_a, dtype_b)
            else:
                try: output_shape = np.broadcast_shapes(shape_a, shape_b)
                except ValueError as exc: raise ValueError("tensor shapes are not broadcast-compatible") from exc
                output_dtype = np.dtype("float64") if name == "div" else np.result_type(dtype_a, dtype_b)
            output_elements = 1
            for dimension in output_shape:
                output_elements *= dimension
                if output_elements * output_dtype.itemsize > self.max_tensor_bytes:
                    raise ValueError("operation output exceeds tensor memory limit")
            if name == "add": out = a + b
            elif name == "sub": out = a - b
            elif name == "mul": out = a * b
            elif name == "div": out = a / b
            else: out = a @ b
        elif name == "relu": out = self.torch.relu(a) if self._is_torch(a) else np.maximum(a, 0)
        elif name == "tanh":
            if not self._is_torch(a) and a.dtype.kind not in "f":
                nbytes = a.size * np.dtype("float64").itemsize
                if nbytes > self.max_tensor_bytes: raise ValueError("operation output exceeds tensor memory limit")
            out = self.torch.tanh(a) if self._is_torch(a) else np.tanh(a)
        else: raise ValueError("unsupported tensor operation")
        return self._store(out, session)

    def _check_device(self, device: Any) -> int:
        if type(device) is not int or device < 0: raise ValueError("invalid device index")
        devices = self.devices()
        if device >= len(devices): raise ValueError("device index out of range")
        if not self.use_cuda and devices[device].get("backend") == "nvidia-smi-inventory-only":
            raise ValueError("NVIDIA GPU detected, but CUDA-enabled PyTorch is unavailable; refusing to run GPU work on CPU")
        return device if self.use_cuda else 0

    def _to_backend(self, arr: np.ndarray, device: int) -> Any:
        if self.use_cuda:
            return self.torch.from_numpy(np.array(arr, copy=True)).to(f"cuda:{device}")
        return np.array(arr, copy=True)

    def _store(self, value: Any, session: str) -> dict:
        if self._is_torch(value): shape = tuple(value.shape); dtype = str(value.dtype).replace("torch.", "")
        else: shape = value.shape; dtype = value.dtype.name
        nbytes = value.nbytes if isinstance(value, np.ndarray) else value.numel() * value.element_size()
        if nbytes > self.max_tensor_bytes: raise ValueError("tensor exceeds memory limit")
        session_bytes = sum(size for handle, size in self._tensor_sizes.items() if self._tensor_sessions.get(handle) == session)
        if session_bytes + nbytes > MAX_SESSION_TENSOR_BYTES: raise ValueError("per-session remote memory limit reached")
        if len(self._tensors) >= 10000: raise ValueError("remote tensor limit reached")
        handle = uuid.uuid4().hex; self._tensors[handle] = value; self._tensor_sessions[handle] = session; self._tensor_sizes[handle] = nbytes
        return {"handle": handle, "shape": list(shape), "dtype": dtype}

    def _valid_handle(self, value: Any) -> str:
        if not isinstance(value, str) or len(value) != 32: raise ValueError("invalid tensor handle")
        return value
    def _get(self, value: Any, session: str) -> Any:
        handle = self._valid_handle(value)
        if handle not in self._tensors or self._tensor_sessions.get(handle) != session: raise ValueError("unknown, released, or unauthorized tensor handle")
        return self._tensors[handle]
    def _is_torch(self, value: Any) -> bool:
        return self.torch is not None and isinstance(value, self.torch.Tensor)


def _torch_precisions(torch: Any, props: Any) -> list[str]:
    values = ["float16", "float32"]
    try:
        if getattr(props, "major", 0) >= 8 and torch.cuda.is_bf16_supported(): values.append("bfloat16")
    except Exception: pass
    if getattr(props, "major", 0) >= 8: values.append("tf32")
    return values


def _query_gpu_utilization() -> dict[int, float]:
    nvidia = shutil.which("nvidia-smi")
    if not nvidia: return {}
    try:
        proc = subprocess.run([nvidia, "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=True)
        values = {}
        for line in proc.stdout.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) == 2: values[int(fields[0])] = float(fields[1])
        return values
    except Exception:
        return {}


class _Handler(BaseHTTPRequestHandler):
    server_version = "NetGPU/0.1"
    def do_POST(self) -> None:
        if self.path != "/v1/call": self._send(404, {"ok": False, "error": {"code": "not_found", "message": "Unknown endpoint"}}); return
        auth = self.headers.get("Authorization", "")
        if not hmac.compare_digest(auth, "Bearer " + self.server.token): self._send(401, {"ok": False, "error": {"code": "unauthorized", "message": "Invalid token"}}); return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if length < 0 or length > self.server.max_request_bytes: raise ValueError("request size limit exceeded")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict): raise ValueError("request must be a JSON object")
            result = self.server.engine.handle(payload)
            self._send(200, {"ok": True, "result": result})
        except Exception as exc:
            self._send(400, {"ok": False, "error": {"code": "invalid_request", "message": str(exc)[:300]}})
    def _send(self, status: int, value: dict) -> None:
        data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)
    def log_message(self, fmt: str, *args: Any) -> None:
        print("[netgpu] " + (fmt % args))


class NetGPUHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_certificate(directory: str | Path) -> tuple[Path, Path, str]:
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    cert, key = directory / "server.crt", directory / "server.key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:3072", "-keyout", str(key), "-out", str(cert), "-sha256", "-days", "30", "-nodes", "-subj", "/CN=NetGPU temporary server", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"], check=True, capture_output=True)
    os.chmod(key, 0o600)
    der = __import__("ssl").PEM_cert_to_DER_cert(cert.read_text())
    return cert, key, hashlib.sha256(der).hexdigest()


def serve(*, host: str = "0.0.0.0", port: int = 8765, token: str | None = None, certfile: str | None = None, keyfile: str | None = None, state_dir: str | None = None, advertised_host: str | None = None) -> None:
    import ssl
    from .transport import ConnectionInfo
    if not (1 <= port <= 65535): raise ValueError("port must be from 1 to 65535")
    token = token or secrets.token_urlsafe(36)
    if len(token) < 32: raise ValueError("token must be at least 32 characters")
    if not certfile or not keyfile:
        state = Path(state_dir or Path.home() / ".netgpu")
        certfile, keyfile, fingerprint = make_certificate(state)
    else:
        der = ssl.PEM_cert_to_DER_cert(Path(certfile).read_text()); fingerprint = hashlib.sha256(der).hexdigest()
    server = NetGPUHTTPServer((host, port), _Handler)
    server.token = token; server.max_request_bytes = MAX_REQUEST_BYTES; server.engine = ComputeEngine()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); context.minimum_version = ssl.TLSVersion.TLSv1_2; context.load_cert_chain(certfile, keyfile)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    shown_host = advertised_host or ("127.0.0.1" if host in ("0.0.0.0", "::") else host)
    info = ConnectionInfo(f"https://{shown_host}:{port}", token, fingerprint)
    print("NetGPU server starting; GPU backend(s): " + ", ".join(d["name"] for d in server.engine.devices()))
    print("Connection string (share privately):\n" + info.encode())
    print("TLS certificate fingerprint: " + fingerprint)
    print("Network note: ensure this HTTPS endpoint is reachable through an authorized provider tunnel or firewall rule. No tunnel is created automatically.")
    try: server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt: print("\nNetGPU server stopping")
    finally: server.server_close()
