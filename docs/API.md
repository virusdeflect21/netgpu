# NetGPU 0.2.0 API

## Remote client

`netgpu.connect(connection_string, timeout=30.0)` verifies the pinned TLS certificate and bearer authentication, then returns a `Client`. The module-level `netgpu.tensor(data, device=0)` and `netgpu.zeros(shape, dtype="float32", device=0)` use the current module-level connection. `netgpu.list_devices()` returns remote device metadata. The `netgpu.cuda` facade reports remote NVIDIA inventory and is not `torch.cuda`.

`RemoteTensor` supports `+`, `-`, `*`, `/`, 2-D `@`, `.relu()`, `.tanh()`, `.numpy()`/`.cpu()`, `.item()`, and `.release()`. One tensor transfer is limited to 32 MiB. The downloaded value is a local NumPy array. `RemoteTensor` is not integrated with PyTorch autograd or `torch.device`.

## Local device detection

`netgpu.local_devices()` returns the detected local execution backend: PyTorch CUDA if available, otherwise PyTorch CPU if installed, otherwise NumPy CPU. When available, `nvidia-smi` adds telemetry. An NVIDIA inventory alone does not mean that local CUDA execution works; install CUDA-enabled PyTorch to use a local NVIDIA GPU.

## Hybrid sessions

`netgpu.hybrid(connection_string=None, mode="local_fallback", **kwargs)` returns a `HybridSession`. The connection may also come from `NETGPU_CONNECTION_STRING`. Supported modes:

- `remote_max`: attempt remote work and raise after the configured remote retry attempts rather than silently switching to local execution.
- `local_fallback`: prefer remote and recompute a supported tensor expression locally after a transport connection failure.
- `local_only`: execute locally without contacting the server.
- `auto`: execute small expressions locally to avoid network round trips and use the remote service otherwise.

`HybridSession.tensor(data)` creates a `HybridTensor`. It retains the source data and expression lineage in client process memory. Supported operations are arithmetic, compatible 2-D matrix multiplication, ReLU, and tanh. `.numpy()` returns the current local or remote result. The `where` attribute indicates `remote` or the local backend used. `session.status()` returns mode and connection health counters/history.

This is best-effort recomputation, not durable checkpointing. It does not preserve remote-only tensors, optimizer/model state, arbitrary programs, RNG state, or CUDA context. Local RAM/VRAM usage is not quota-managed by a disk-backed checkpoint service. Server-side validation errors are not interpreted as network outages.

`netgpu.configure(**options)` stores client preference fields and returns the resulting preference dictionary. Accepted keys are `mode`, `local_device`, `remote_device`, `failover`, `local_cache_gb`, `ram_cache_gb`, `checkpoint_interval`, and `reconnect`. These preferences do not create a cache, implement checkpointing, or control failover; select actual execution behavior with `netgpu.hybrid(..., mode=...)`.

## CLI

Commands include `serve`, `connect`, `devices`, `status`, `disconnect`, `benchmark`, `doctor`, `local`, `reconnect`, and `run`. `connect` saves the bearer connection string for later commands; keep the local config private. `run` sets `NETGPU_MODE` and, if configured, `NETGPU_CONNECTION_STRING`, then starts the supplied command locally. The script must explicitly use the hybrid API; `run` does not intercept CUDA or remotely execute the process.
