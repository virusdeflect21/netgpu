# NetGPU v0.2.0

NetGPU 0.2.0 adds local device discovery and a replay-based hybrid tensor API to the authenticated remote tensor prototype.

## Changes

- Added `netgpu.local_devices()` and `netgpu local` for local PyTorch CUDA/CPU or NumPy CPU detection, with `nvidia-smi` metadata when available.
- Added `netgpu.hybrid()` with `remote_max`, `local_fallback`, `local_only`, and `auto` modes.
- Hybrid tensors retain source arrays and expression lineage in client memory and can replay the supported operations locally when a network connection fails.
- Added `netgpu reconnect` and `netgpu run` CLI commands. `run` launches a local subprocess with NetGPU environment settings; it does not remote arbitrary programs.
- Added seven hybrid tests for remote execution, outage fallback, reconnection after server restart, and local-only behavior.

## Important boundaries

This is not transparent CUDA or PyTorch device virtualization. Fallback is expression replay for the supported tensor API; it is not durable checkpointing, optimizer-state replication, or arbitrary application recovery. Local fallback may consume substantial client memory. All tests ran on CPU-only hardware. CUDA kernels, real RTX fallback, and GPU performance were not verified.

## Release assets

The GitHub release provides `netgpu-0.2.0-py3-none-any.whl`, `netgpu-0.2.0.tar.gz`, `netgpu-0.2.0-complete.zip`, and `netgpu-0.2.0-SHA256SUMS.txt`. Install the wheel with `python -m pip install netgpu-0.2.0-py3-none-any.whl`.

See the README and `docs/` for setup, API behavior, security notes, and test coverage.
