# NetGPU architecture and compatibility

## Remote protocol

The client uses HTTPS POST requests to `/v1/call`. Each request has a request identifier, client session identifier, operation name, and JSON parameters. The server checks a bearer token; the client pins the SHA-256 digest of the server's DER-encoded certificate. Connection strings require HTTPS.

Numeric arrays are serialized as NumPy `.npy` data with object arrays disabled, then base64 encoded in JSON. A tensor transfer is limited to 32 MiB. The server validates size, dtype, and rank before converting arrays to server-side PyTorch CUDA tensors when available. Otherwise, protocol operations use the CPU backend. Handles and intermediate results remain in server memory until fetched or released. A process restart loses all remote handles.

The server accepts only an allowlist of tensor operations. Requests and tensor sizes are bounded, and handles are scoped to a client session. Transport is synchronous; there is no graph batching, chunked transfer, QUIC, or gRPC transport in this release.

## Local device detection

`netgpu.local_devices()` checks for a CUDA-enabled PyTorch runtime first and reports device properties and memory from PyTorch. It may add telemetry returned by `nvidia-smi`. If CUDA PyTorch is not available, it reports PyTorch CPU or NumPy CPU as the execution backend. An `nvidia-smi` inventory without usable PyTorch CUDA does not mean NetGPU can execute local operations on that GPU.

## Hybrid tensor execution

`netgpu.hybrid()` creates a `HybridSession`. A `HybridTensor` stores its source array or an expression node referencing parent tensors and an operation. Remote execution materializes those nodes as remote tensor handles. The same expression can be evaluated by `LocalEngine` using local PyTorch CUDA, PyTorch CPU, or NumPy CPU. When the remote operation raises a transport connection error, `local_fallback` and `auto` can materialize/replay the lineage locally. `remote_max` retries and raises instead of silently changing execution location. `local_only` avoids the network; `auto` executes small expressions locally.

This replay is a limited form of recomputation, not transparent state failover. Input arrays and expression lineage remain in client process memory. It only supports the operations implemented by `HybridTensor` and `LocalEngine`, and the source arrays may consume significant RAM. There is no configurable cache quota or disk checkpoint. A local allocation can fail from insufficient GPU or system memory. A `RemoteError` from server validation or unsupported operation is not interpreted as a connectivity failure.

After the remote server restarts, old server handles are lost. A hybrid tensor can be reconstructed from client-retained lineage when later used, but the former server process is not resumed. This does not restore optimizer state, arbitrary Python execution, RNG state, CUDA streams/contexts, or tensors that were only present remotely. Users must validate numerical tolerances and workload semantics.

## PyTorch and graphics boundary

The client `RemoteTensor` is not a `torch.Tensor`. This package does not register a PyTorch PrivateUse1 backend, autograd rules, local CUDA allocator, or Windows driver. `torch.device("netgpu:0")`, direct PyTorch module placement, transparent CUDA interception, and existing Windows applications/games are not supported.

## Research background

See `docs/RESEARCH.md` for the reviewed approaches SCUDA, rCUDA, Cricket, PyTorch RPC, and PrivateUse1. Their existence does not make a Python facade equivalent to a virtual device driver.
