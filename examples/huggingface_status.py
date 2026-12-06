"""Status-only note: direct Transformers execution on RemoteTensor is not supported.

This example does not download a model or imply remote HF support. Current
workaround: run Transformers wholly on the server in a separately managed
application, or use supported NetGPU elementwise/matmul primitives manually.
"""
print("NetGPU 0.1.0 does not support Hugging Face Transformers/Diffusers model placement.")
print("Use examples/remote_ops.py for the supported remote tensor API.")
