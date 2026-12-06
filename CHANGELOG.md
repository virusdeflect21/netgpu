# Changelog

## 0.2.0

- Added local accelerator detection through PyTorch CUDA, PyTorch CPU, or NumPy CPU, with `nvidia-smi` telemetry when available.
- Added `netgpu.hybrid()` and four explicit modes: `remote_max`, `local_fallback`, `local_only`, and `auto`.
- Added replay of supported tensor-expression lineage from client-retained source arrays after network transport failure. This is not a durable checkpoint, GPU-context migration, or recovery of server-only state.
- Added health/status snapshots plus `netgpu local`, `netgpu reconnect`, and `netgpu run`. The `run` helper starts a local child process; that process must explicitly use the hybrid API.
- Added seven hybrid tests for CPU fallback, unreachable-at-start, server loss, server restart/reconnect, and local-only behavior.

## Not in this release

PyTorch `netgpu:0` device backend / PrivateUse1, CUDA API forwarding, graph execution, binary/chunked transport, relay, persistent checkpointing, model training/autograd, GUI graphs, gaming, and graphics acceleration. CUDA hardware and local RTX fallback were not available for release testing.
