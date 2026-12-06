# NetGPU v0.1.0

First experimental release of NetGPU, a Python client/server prototype for authenticated remote tensor operations.

## Highlights

- TLS-protected HTTPS with bearer authentication and client-side certificate pinning.
- CUDA device metadata reporting via CUDA-enabled PyTorch on a remote Linux server; limited inventory via `nvidia-smi` otherwise.
- Session-scoped server-side tensor handles, bounded memory, idempotent request replay, and safe numeric-array serialization.
- Remote zero creation, arithmetic, matrix multiplication, ReLU, tanh, and explicit result fetch.
- Python API, command-line client/server, Tkinter GUI source, Linux/Windows setup scripts, examples, and CPU/TLS integration tests.

## Release assets

- `netgpu-0.1.0-py3-none-any.whl`: install with `python -m pip install netgpu-0.1.0-py3-none-any.whl`.
- `netgpu-0.1.0.tar.gz`: Python source distribution.
- `NetGPU-0.1.0-complete.zip`: source tree plus wheel and source distribution.

## Verification and limitations

All 11 local CPU protocol/TLS tests passed during release preparation. No NVIDIA GPU or PyTorch installation was available in the build environment, so CUDA execution and real-GPU discovery were not tested. Windows GUI source is included, but a signed `.exe` is not. PyTorch autograd/device backend, training, transparent CUDA interception, failover/checkpoint recovery, model sharding, and graphics acceleration are not implemented. See the README and `docs/` for the supported API and security boundaries.
