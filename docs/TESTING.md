# Test record

The automated suite is in `tests/test_netgpu.py` and uses Python `unittest`. It covers safe array decoding, operation allowlisting, session isolation, request idempotency, tensor math, TLS pin verification, authentication rejection and client/server round trips.

The intended verification command is:

```bash
python -m unittest discover -s tests -v
```

The development environment used for this 0.1.0 package build has Python 3.12, NumPy, OpenSSL and no PyTorch installation or NVIDIA GPU. Therefore protocol-level operations ran on the CPU backend. CUDA kernels, CUDA hardware discovery, Windows 11 behavior, Colab/Kaggle reachability, latency/loss behavior and performance were not measured. No GPU benchmark results are claimed.
