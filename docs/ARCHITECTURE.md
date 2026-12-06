# NetGPU architecture and compatibility

## Data path

The client uses HTTPS POST requests to `/v1/call`. Each request has a random request identifier, a client session identifier, an operation name and JSON parameters. The server verifies a bearer token using constant-time comparison. The client pins the SHA-256 digest of the server's DER-encoded TLS certificate. HTTPS is mandatory in the connection-string parser.

Input arrays are encoded as NumPy `.npy` payloads with object arrays disabled; they are carried inside JSON as base64. A single tensor transfer is limited to 32 MiB because the first protocol uses bounded JSON requests/responses and has no chunked transfer support. The server validates payload size, rank and numeric dtype before converting the array to a PyTorch tensor on a CUDA device, if CUDA-enabled PyTorch is available. Otherwise, it uses NumPy on CPU, reported explicitly. GPU tensor handles and intermediate outputs stay in the server process. Only `.numpy()`/`.cpu()` reads tensor data back.

Each operation is selected from a fixed allowlist. Request results are deduplicated by session and request ID in a bounded in-memory cache. Handles are random, are scoped to the creating session, and are lost when the server process exits. `session.close` removes only that session's handles. This is process-local state, not durable recovery or a distributed transaction log.

## Actual supported API

The native Python API can discover server devices and create numeric arrays or zero tensors. It supports binary arithmetic, matrix multiplication, ReLU, tanh, shape/dtype metadata, result fetch and handle release. Device metadata on the CUDA path is read from `torch.cuda.get_device_properties` and `torch.cuda.mem_get_info`. If PyTorch CUDA is unavailable, the service may query `nvidia-smi` for limited inventory; computation still uses CPU in that case.

Transport operations are synchronous and usually one HTTP round trip per operation. Tensor handles avoid retransmitting intermediate arrays, but there is no graph batching, QUIC, gRPC, async scheduler or adaptive transfer logic in 0.1.0.

## Why a Python wrapper is not a Windows GPU

`torch.device("netgpu:0")` only parses a device string; it does not install tensor allocators, storage, kernel dispatch, streams, events, autograd rules, or native driver integration. NetGPU 0.1.0 therefore provides neither a PyTorch PrivateUse1 backend nor transparent CUDA interception. For the same reason it cannot make existing Windows applications or games see the remote GPU. A real Windows virtual device would need a dedicated, signed driver and device/runtime integration, outside this Python package.

## Failover and checkpoint boundary

The client does not migrate live allocations or in-flight CUDA contexts. If the connection is lost, tensors on the server cannot be recovered unless explicitly fetched or independently checkpointed. In this version operations are not durable, and `configure(failover=True)` merely stores a user preference—it does not implement failover. Workload continuation, optimizer-state replication, automatic local-GPU fallback, local tensor cache and checkpoint recovery are not implemented.

## Research background

The researched comparison of SCUDA, rCUDA, Cricket, PyTorch RPC and PrivateUse1 is in `docs/RESEARCH.md`. These technologies do not make a thin Python facade equivalent to a virtual GPU driver.
