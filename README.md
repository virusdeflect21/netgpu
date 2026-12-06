# NetGPU

**Experimental remote tensor computation with replay-based local fallback.** NetGPU provides a Python client for a Linux compute server. Supported tensor operations can run on its NVIDIA GPU when CUDA-enabled PyTorch is installed. With `netgpu.hybrid()`, supported tensor expressions retain their source arrays locally and can be recomputed on the local CUDA GPU, PyTorch CPU, or NumPy CPU after a network failure.

> **Important scope:** NetGPU is not a virtual GPU driver. It does not make Windows Device Manager, `torch.cuda`, or arbitrary PyTorch programs see a remote GPU. Hybrid fallback replays a limited deterministic tensor expression from locally retained inputs. It is not checkpointing, replication of remote memory, or transparent migration of training state. CUDA hardware was not available during release testing.

## Features in v0.2.0

The release combines the authenticated remote-tensor API with local device detection and four execution modes: `remote_max`, `local_fallback`, `local_only`, and `auto`. The hybrid API records expression lineage and can replay supported operations locally after a transport error. The CLI adds `local`, `reconnect`, and `run`; the latter launches a local child process with NetGPU environment variables. It does not run arbitrary programs remotely.

The server supports persistent tensor handles, zero allocation, arithmetic, 2-D matrix multiplication, ReLU, and tanh. It uses TLS 1.2+, bearer authentication, certificate pinning, bounded request/memory limits, session-scoped handles, and safe numeric-array serialization. Each tensor transfer is limited to **32 MiB**. Operations are synchronous; graph batching, streaming, and async pipelining are not included.

## Install

Python 3.10+ is required. Download the wheel from [GitHub Releases](https://github.com/virusdeflect21/netgpu/releases), then install it:

```powershell
py -3 -m pip install .\netgpu-0.2.0-py3-none-any.whl
```

On Linux or macOS, use `python3 -m pip install ./netgpu-0.2.0-py3-none-any.whl`. NumPy is installed automatically. For remote GPU execution, install a CUDA-compatible PyTorch build on the Linux server using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install NetGPU. The client does not need local CUDA for remote-only operation. A CUDA-enabled PyTorch build on the client is needed to use a local NVIDIA GPU for fallback; without it, fallback uses PyTorch CPU or NumPy CPU.

For a source checkout, run `python -m pip install .`. NetGPU 0.2.0 is not published on PyPI, so `pip install netgpu` is not yet available from the public package index.

## Start a Linux server

On a Linux machine with a compatible NVIDIA driver and CUDA-enabled PyTorch:

```bash
netgpu serve --host 0.0.0.0 --port 8765 --advertised-host gpu.example.net
```

The server creates a temporary self-signed certificate and a random bearer token when credentials are not provided. It prints a private `ngpu1:` connection string; treat it like a password. The server must be reachable over HTTPS. NetGPU does not create tunnels or bypass provider restrictions. The generated certificate expires after 30 days. For production, configure a managed certificate with `--certfile` and `--keyfile`; clients need a new pinned connection string after certificate rotation.

Colab and Kaggle templates are in [`examples/`](examples/). They require a provider-authorized reachable HTTPS endpoint and do not bypass notebook restrictions or session limits.

## Remote tensor API

```python
import netgpu
import numpy as np

client = netgpu.connect("ngpu1:PASTE_PRIVATE_CONNECTION_STRING")
print(netgpu.cuda.device_count())
print(netgpu.cuda.get_device_name(0))
print(netgpu.cuda.get_device_properties(0))
print(netgpu.cuda.mem_get_info(0))  # (free_bytes, total_bytes)

x = netgpu.tensor(np.array([[1, 2], [3, 4]], dtype=np.float32))
w = netgpu.tensor(np.eye(2, dtype=np.float32))
y = (x @ w + 2).relu()
print(y.numpy())  # explicitly downloads as a local NumPy array
for t in (x, w, y): t.release()
netgpu.disconnect()
```

`RemoteTensor` is not a `torch.Tensor`. `netgpu.cuda` is a remote hardware-information facade, not `torch.cuda`. PyTorch device placement (`torch.device("netgpu:0")`), autograd, ordinary `torch.nn.Module` placement, optimizers, Transformers, and Diffusers are unsupported.

## Hybrid and local fallback

```python
import netgpu
import numpy as np

print(netgpu.local_devices())
session = netgpu.hybrid("ngpu1:PASTE_PRIVATE_CONNECTION_STRING", mode="local_fallback")
a = session.tensor(np.ones((64, 64), dtype=np.float32))
b = a @ a + 1
print(b.numpy())
print(b.where, session.status())
```

`local_fallback` prefers the server and recomputes a supported expression locally after a transport connection failure. `remote_max` retries and raises instead of falling back. `local_only` avoids the network. `auto` runs small operations locally to avoid a round trip. A local fallback may consume substantial RAM or VRAM and can still fail if memory is insufficient. The lineage is held in client memory; no disk checkpoint is written. It cannot recover tensors that existed only on the server, optimizer state, arbitrary Python execution, RNG state, or CUDA contexts. Server restart loses remote handles; a later operation may rebuild a hybrid tensor from its local lineage, but it does not resume the former server process. Validate numerical behavior for your workload.

## CLI and GUI

```bash
netgpu doctor
netgpu local
netgpu connect "ngpu1:PASTE_PRIVATE_CONNECTION_STRING"
netgpu devices
netgpu status
netgpu reconnect --retries 5
netgpu run --mode local_fallback python my_netgpu_script.py
netgpu disconnect
netgpu-gui
```

`netgpu run` starts a local child process with `NETGPU_MODE` and (if configured) `NETGPU_CONNECTION_STRING`; the script must explicitly use `netgpu.hybrid()`. It does not intercept `torch.cuda`. The CLI stores the connection string in the current user's config directory. Treat it as a secret and remove it with `netgpu disconnect`. The Tkinter GUI is source-only; no signed Windows executable is included.

`netgpu benchmark` reports client wall time, including network calls. It is not a native GPU throughput benchmark.

## Status and limitations

| Available in 0.2.0 | Not implemented or not verified |
| --- | --- |
| Authenticated HTTPS remote tensor API | Windows virtual GPU device or CUDA interception |
| Local detection and limited expression replay on connection failure | PrivateUse1 backend, autograd, ordinary model training |
| CPU/TLS failover and restart/reconnect tests | Durable checkpoints or optimizer-state recovery |
| CLI, source GUI, wheel/sdist build configuration | Transformers/Diffusers, model sharding, graphics/game acceleration |
| 18 tests passed on CPU protocol backend | GPU kernels, RTX fallback, Windows 11 end-to-end and performance |

See [API](docs/API.md), [Architecture](docs/ARCHITECTURE.md), [Security](docs/SECURITY.md), [Testing](docs/TESTING.md), [Troubleshooting](docs/TROUBLESHOOTING.md), and [Research](docs/RESEARCH.md).

## Test

```bash
python -m unittest discover -s tests -v
```

The uploaded v0.2.0 source tree passed 18 tests in the available CPU-only environment. Tests use a local HTTPS server and simulate server loss/restart; they do not establish GPU operation correctness. No CUDA-enabled PyTorch or NVIDIA GPU was available, so real GPU execution, local RTX fallback, and GPU performance remain unverified.

## License

MIT. See [`LICENSE`](LICENSE).
