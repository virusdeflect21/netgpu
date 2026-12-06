# Troubleshooting

## `netgpu connect` cannot reach the server

Check that the advertised host and port resolve from the client and that the server is listening. A server bound to `0.0.0.0` is listening on interfaces, but that does not mean the public internet can reach it. Configure an allowed firewall rule or provider-approved tunnel. NetGPU does not automatically make a Colab or Kaggle process public.

## TLS fingerprint mismatch

The fingerprint is a pin for the exact server certificate. If the server certificate was regenerated or replaced, its old connection string must not be reused. Obtain the new connection string from the server operator via a trusted private channel. Do not disable certificate checking.

## Unauthorized response

Check that the connection string was copied intact and belongs to the currently running server. A server restart with a different token invalidates older strings. Treat the full string as a password.

## Device list shows CPU protocol backend

The server did not detect a usable CUDA-enabled PyTorch setup. On the remote Linux host, verify the NVIDIA driver with `nvidia-smi`, install a compatible CUDA-enabled PyTorch wheel, and check `python -c 'import torch; print(torch.cuda.is_available())'`. NetGPU's CPU backend is intended for protocol testing and does not accelerate computation.

## Memory limit or unsupported dtype

The current wire protocol accepts numeric bool, integer and floating-point arrays. Object arrays, complex values, unsupported types and payloads larger than configured limits are rejected. Each tensor is limited to 32 MiB. Large uploads are not chunked in this release.

## Windows GUI does not start

The GUI is optional and uses Python's Tkinter. Install a Python distribution that includes Tcl/Tk, then run `python -m netgpu.gui` in a terminal. This project currently ships Python GUI source, not a packaged `.exe`.

## Tensor handle is unavailable

Remote handles are in-memory and tied to the session that created them. They disappear when the server exits, when the client closes its session, or when a tensor is released. In hybrid mode, a later supported operation may replay an expression from client-retained inputs; this is not a durable remote checkpoint or restoration of arbitrary model/training state.
