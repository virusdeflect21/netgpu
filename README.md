# NetGPU

**Experimental remote tensor computation for Python.** NetGPU lets a Python client send supported tensor operations to a Linux server, where CUDA-enabled PyTorch can execute them on an NVIDIA GPU. Intermediate tensors stay on the server until the client explicitly fetches a result.

> **Scope:** NetGPU 0.1.0 is a small remote-compute prototype, not a virtual GPU driver. It does not make Windows Device Manager, `torch.cuda`, or arbitrary PyTorch programs see a remote GPU. The tested release uses CPU protocol tests; CUDA execution has not been verified in the build environment.

## Features

- TLS 1.2+ HTTPS transport, random bearer token, and client-side SHA-256 certificate pinning.
- Remote GPU metadata from CUDA-enabled PyTorch, including device name and VRAM totals/free; a limited `nvidia-smi` inventory is clearly distinguished from CUDA execution.
- Persistent server-side tensor handles with a deliberately small operation set: arithmetic, matrix multiplication, ReLU, tanh, and zero allocation.
- Session-scoped handles, bounded requests and memory, replay deduplication, safe numeric-array serialization, and no remote shell or pickle loading.
- Python API, CLI, Tkinter device viewer source, Linux and Windows install helpers, examples, and CPU protocol tests.

Each tensor transfer is limited to **32 MiB** in this version. Operations are synchronous HTTPS calls; larger-transfer chunking, graph batching, and async pipelining are not implemented.

## Install

Download the wheel from the [GitHub Releases](../../releases) page, then install it with Python 3.10 or newer:

```powershell
py -3 -m pip install .\netgpu-0.1.0-py3-none-any.whl
```

On Linux/macOS, use `python3 -m pip install ./netgpu-0.1.0-py3-none-any.whl`. NumPy installs as a dependency. For CUDA execution, install a CUDA-compatible PyTorch build **on the Linux GPU server** using the [official PyTorch instructions](https://pytorch.org/get-started/locally/) before installing NetGPU. The Windows client does not need local CUDA for this explicit remote API.

To install from a source checkout instead:

```bash
python -m pip install .
```

NetGPU 0.1.0 is not published to PyPI; `pip install netgpu` is not available unless a future release is published there.

## Start a server

On a Linux machine with a compatible NVIDIA driver and CUDA-enabled PyTorch:

```bash
netgpu serve --host 0.0.0.0 --port 8765 --advertised-host gpu.example.net
```

The first run creates a temporary self-signed certificate and generates a bearer token. The server prints a private `ngpu1:` connection string. Copy it securely to the client. The host and port must be reachable over HTTPS; NetGPU does not create a tunnel or make a notebook endpoint public.

For a server with a managed certificate, pass `--certfile` and `--keyfile`. NetGPU pins the exact certificate presented by the server, so clients must receive the new connection string after certificate rotation. The built-in certificate expires after 30 days. Avoid exposing an arbitrary internet-facing port; see [Security](docs/SECURITY.md).

Colab and Kaggle notebook templates are in [`examples/`](examples/). They require a provider-authorized, reachable HTTPS endpoint and do not bypass notebook restrictions or session limits.

## Use the remote tensor API

```python
import netgpu
import numpy as np

client = netgpu.connect("ngpu1:PASTE_PRIVATE_CONNECTION_STRING")

# These query the real server hardware inventory.
print(netgpu.cuda.device_count())
print(netgpu.cuda.get_device_name(0))
print(netgpu.cuda.get_device_properties(0))
print(netgpu.cuda.mem_get_info(0))  # (free_bytes, total_bytes)

# Upload inputs once. Intermediate operations use remote handles.
x = netgpu.tensor(np.array([[1, 2], [3, 4]], dtype=np.float32))
w = netgpu.tensor(np.eye(2, dtype=np.float32))
y = (x @ w + 2).relu()

print(y.numpy())  # Explicitly downloads the result as a NumPy array.
for tensor in (x, w, y):
    tensor.release()
netgpu.disconnect()
```

`netgpu.cuda` is a small hardware-information facade, **not** `torch.cuda`. `RemoteTensor` is not a `torch.Tensor`. It does not support autograd, `.to(torch.device("netgpu:0"))`, ordinary `torch.nn.Module` placement, optimizer training, Transformers, or Diffusers.

## CLI and GUI

```bash
netgpu doctor
netgpu connect "ngpu1:PASTE_PRIVATE_CONNECTION_STRING"
netgpu devices
netgpu status
netgpu benchmark --size 512 --repeat 3
netgpu disconnect
netgpu-gui
```

The CLI stores the connection string in the current user's configuration directory so later invocations can reuse it. Treat it as a password; `netgpu disconnect` removes the saved connection. The GUI uses Tkinter and is provided as Python source. A Windows packaging recipe is in [`scripts/build-windows.ps1`](scripts/build-windows.ps1), but no signed Windows executable is included.

The benchmark reports elapsed client wall time, including network round trips. It is not a native GPU throughput benchmark and no performance result is claimed here.

## Verified vs. not yet implemented

| Available in 0.1.0 | Not available or not verified |
| --- | --- |
| Authenticated HTTPS client/server | Windows virtual GPU device/driver |
| CPU protocol backend and integration tests | Transparent CUDA API interception |
| Remote array/zero creation and selected math ops | PyTorch PrivateUse1 device backend or autograd |
| Session-scoped handles and real metadata when CUDA is available | Training, optimizer state, HF Transformers, Diffusers |
| CLI, GUI source, examples, build scripts | Automatic failover, checkpoint recovery, local GPU cache |
| Wheel, source distribution, and test suite | Multi-server model sharding and graphics/game acceleration |

See [Architecture](docs/ARCHITECTURE.md), [API reference](docs/API.md), [Security](docs/SECURITY.md), [Troubleshooting](docs/TROUBLESHOOTING.md), and [research notes](docs/RESEARCH.md) for detailed boundaries.

## Test locally

```bash
python -m unittest discover -s tests -v
```

The test suite uses a CPU backend and a locally generated TLS certificate. In this build environment, all 11 protocol/TLS tests passed. No NVIDIA GPU or PyTorch installation was available, so CUDA hardware discovery and kernels remain unverified.

## License

MIT. See [`LICENSE`](LICENSE).
