# Kaggle Notebook cell example (subject to current provider rules):
# !pip install netgpu
# Install a compatible CUDA-enabled PyTorch build only if supported in the image.
import netgpu
netgpu.serve(host="0.0.0.0", port=8765, advertised_host="YOUR_AUTHORIZED_HTTPS_HOST")
# Kaggle notebook networking may not expose a reachable inbound HTTPS port.
# Use only documented, permitted provider networking. No keep-alives, session
# limit bypass, or tunnel is implemented here.
