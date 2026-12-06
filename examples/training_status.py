"""Training integration status and safe boundary example."""
import os
import numpy as np
import netgpu

c = netgpu.connect(os.environ["NETGPU_CONNECTION_STRING"])
# This performs a remote forward-style matrix operation only. It is not an
# autograd graph; gradients, optimizers, and checkpoint resume are unsupported.
x = netgpu.tensor(np.ones((8, 4), dtype=np.float32))
w = netgpu.tensor(np.ones((4, 3), dtype=np.float32))
y = x @ w
print("Forward output shape:", y.shape)
print("No backward()/optimizer/checkpoint API is provided in this release.")
for t in (x, w, y): t.release()
netgpu.disconnect()
