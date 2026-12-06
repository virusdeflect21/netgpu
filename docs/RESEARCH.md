# Existing remote-GPU approaches reviewed

These projects solve different layers of the problem. CUDA interposition, distributed RPC, and a custom PyTorch device backend are not interchangeable. The key design consequence for NetGPU is to begin with an explicit, allowlisted client/server tensor protocol rather than claim transparent GPU virtualization.

## SCUDA

SCUDA's documented client loads a CUDA shim using `LD_PRELOAD` and forwards CUDA API calls over TCP to a CUDA server. It is an API-interposition project, not a Python tensor RPC library. The repository describes selected CUDA/cuBLAS examples, but its benchmark items remain TODO, and the original workflow is Linux-oriented. The original repository now points to LUPINE, a newer continuation; its capabilities must not be attributed to the older SCUDA README without checking which code is used. These sources do not establish native Windows Python compatibility or complete PyTorch operator compatibility. [1] [2] [3]

**NetGPU implication:** keep the client API explicit, marshal only supported numeric tensors and operations, and leave CUDA allocation and execution on the server. Do not emulate pointers or advertise general CUDA compatibility.

## rCUDA

rCUDA is an API-remoting middleware aimed at exposing remote NVIDIA GPUs to supported CUDA applications. The published implementations are historical and version-specific, with papers describing CUDA 5-era through CUDA 7.0 support. Older materials document Linux as the supported platform and only an alpha Windows version. The legacy project domain no longer provides clear current project downloads, so current maintenance and compatibility are unverified. It is not a ready-made Windows-to-Linux PyTorch client. [4] [5] [6]

**NetGPU implication:** use an explicit client/server boundary with authenticated transport and keep remote execution in a server-owned CUDA context. Measure end-to-end transfer and round-trip costs; historical cluster interconnect results do not predict internet performance.

## Cricket

Cricket is an MIT-licensed CUDA virtualization layer from RWTH-ACS. It intercepts CUDA calls in a dynamically linked client and forwards them through RPC to a GPU-side process. Its documented setup is Linux-oriented and distinguishes ordinary TCP transfers from faster pinned-memory/RDMA or shared-memory paths. The project's PyTorch instructions call that integration experimental and describe a patched source build based on PyTorch 1.13.1. The repository's recent activity does not by itself guarantee ongoing support. [7] [8] [9]

**NetGPU implication:** make handles opaque and session-scoped; never treat a remote pointer as a local pointer. Begin with standard HTTPS/TCP rather than specialized cluster transports. Be explicit that this is not transparent CUDA forwarding.

## PyTorch RPC

PyTorch RPC provides worker-to-worker calls and remote references through TensorPipe. The documentation describes synchronous/asynchronous RPC and device maps, but marks CUDA support beta and lists significant limitations. It explicitly says CUDA tensors are not supported as RPC arguments/results in the documented contract and recommends moving them to CPU for communication, then moving them to the desired device on the callee. The docs describe maintenance-mode status, and Windows TensorPipe compatibility is not guaranteed by the reviewed materials. [10] [11] [12]

**NetGPU implication:** borrow explicit placement and worker boundaries, not the assumption that RPC makes arbitrary remote CUDA tensors local. A narrow, independently testable protocol can serve a Windows client without requiring it to initialize PyTorch distributed RPC.

## PyTorch PrivateUse1

PrivateUse1 is a reserved PyTorch dispatcher device key for out-of-tree hardware backends. Implementers must provide relevant operator kernels and device integration; the extension point provides no network transport, remote allocator, or CUDA virtualization. PyTorch RPC is separate, and the RPC CUDA limitations still apply. [13] [14] [10]

**NetGPU implication:** treat a PrivateUse1 integration as a substantial later project, only after implementing and testing device/storage semantics, operator coverage and autograd. A string such as `netgpu:0` alone does not create a device backend.

## References

[1]: https://github.com/RogueServitor-495/scuda/blob/main/README.md "SCUDA project README"
[2]: https://github.com/lupinemachines/lupine "LUPINE repository"
[3]: https://github.com/lupinemachines/lupine/issues/744 "LUPINE project discussion"
[4]: https://network.nvidia.com/pdf/whitepapers/rCUDA_Middleware_and_Applications.pdf "rCUDA Middleware and Applications"
[5]: https://www.sciencedirect.com/science/article/pii/S0167819114001227 "rCUDA project publication"
[6]: https://www.rcuda.net "Legacy rCUDA project domain"
[7]: https://github.com/RWTH-ACS/cricket "Cricket repository"
[8]: https://raw.githubusercontent.com/RWTH-ACS/cricket/master/docs/pytorch.md "Cricket PyTorch integration notes"
[9]: https://onlinelibrary.wiley.com/doi/full/10.1002/cpe.6474 "Cricket paper"
[10]: https://docs.pytorch.org/docs/stable/rpc.html "PyTorch RPC documentation"
[11]: https://proceedings.mlsys.org/paper_files/paper/2023/hash/47d096470b10eba0c1805697c4445101-Abstract-mlsys2023.html "TensorPipe paper"
[12]: https://github.com/pytorch/pytorch/issues/149393 "PyTorch RPC maintenance discussion"
[13]: https://docs.pytorch.org/tutorials/advanced/privateuseone.html "PyTorch PrivateUse1 backend tutorial"
[14]: https://docs.pytorch.org/tutorials/advanced/extend_dispatcher.html "Extending the PyTorch dispatcher"
