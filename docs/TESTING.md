# Test record

Run the suite with:

```bash
python -m unittest discover -s tests -v
```

The v0.2.0 source tree passed 18 tests in the available environment. The 11 core tests cover safe array decoding, operation allowlisting, session isolation, replay deduplication, tensor arithmetic and size limits, TLS pin verification, authentication rejection, and client/server round trips. Seven hybrid tests cover local backend detection, supported remote expression execution, fallback after a simulated server outage, reconnection after server restart, `remote_max` errors, local-only mode, and startup with an unavailable server.

The test environment had Python 3.12 and NumPy but no CUDA-enabled PyTorch and no NVIDIA GPU. Hybrid failover tests use the CPU backend and a local HTTPS server. They do not validate RTX 3060 fallback, CUDA numerical parity, GPU memory pressure, real internet packet loss, 10–200 ms latency, Windows 11, or Colab/Kaggle reachability. No GPU performance measurements are claimed.
