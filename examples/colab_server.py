# Google Colab notebook cell example (subject to current provider rules):
# !pip install netgpu
# !pip install torch  # select a build compatible with the runtime; follow official PyTorch guidance
#
# Start NetGPU on a GPU runtime:
import netgpu
netgpu.serve(host="0.0.0.0", port=8765, advertised_host="YOUR_AUTHORIZED_HTTPS_HOST")
# This does not create a public endpoint. Connect only via an ingress/networking
# mechanism explicitly permitted by the provider. Never evade session limits.
