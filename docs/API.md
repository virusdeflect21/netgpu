# NetGPU Python API

## Connection

`netgpu.connect(connection_string, timeout=30.0)` parses an `ngpu1:` connection string, checks the pinned TLS certificate and authenticates with the server. It returns a `Client`. `netgpu.disconnect()` closes the default module-level session. `netgpu.list_devices()` returns dictionaries with device index/name, memory totals/free/used, backend and available precision metadata where detected. `netgpu.status()` reports the current server device inventory and stored client preferences.

## Device information

`netgpu.cuda.device_count()`, `get_device_name(index)`, `get_device_properties(index)` and `mem_get_info(index)` query the remote server. `mem_get_info` returns `(free_bytes, total_bytes)`. This intentionally is not `torch.cuda` and does not create a device in Windows Device Manager.

## Remote tensors

`netgpu.tensor(data, device=0)` uploads a numeric array. `netgpu.zeros(shape, dtype="float32", device=0)` allocates on the remote backend. `RemoteTensor` has `shape`, `dtype`, and `device` metadata and supports `+`, `-`, `*`, `/`, `@`, `.relu()` and `.tanh()`. Binary operations accept another handle from the same client or a finite scalar. `.numpy()` and `.cpu()` download an immutable NumPy array; `.item()` downloads a scalar; `.release()` deletes a handle. A `RemoteTensor` is not a `torch.Tensor` and does not support autograd.

## Configuration

`netgpu.configure(**options)` stores preference fields (`mode`, `local_device`, `remote_device`, `failover`, `local_cache_gb`, `ram_cache_gb`, `checkpoint_interval`, `reconnect`). In 0.1.0 these are descriptive settings only. Failover, cache allocation, checkpointing and reconnect policy are not implemented.

## Server

`netgpu.serve(host="0.0.0.0", port=8765, token=None, certfile=None, keyfile=None, state_dir=None, advertised_host=None)` starts a blocking TLS HTTPS server. The CLI exposes the same options as `netgpu serve --help`. A generated temporary certificate and random bearer token are used if none are supplied.

## CLI

Commands: `serve`, `connect`, `devices`, `status`, `disconnect`, `benchmark` and `doctor`. `netgpu connect <connection-string>` validates and saves the private string for later CLI processes. Set `NETGPU_CONNECTION_STRING` to override the saved value. `netgpu disconnect` deletes the saved credential.
