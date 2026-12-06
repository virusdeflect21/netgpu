"""Minimal supported remote tensor example. Set NETGPU_CONNECTION_STRING first."""
import os
import numpy as np
import netgpu

client = netgpu.connect(os.environ["NETGPU_CONNECTION_STRING"])
print("Remote devices:", netgpu.list_devices())
x = netgpu.tensor(np.array([[1, 2], [3, 4]], dtype=np.float32))
w = netgpu.tensor(np.eye(2, dtype=np.float32))
result = (x @ w + 1).relu()
print("Remote result:\n", result.numpy())
result.release(); w.release(); x.release()
netgpu.disconnect()
