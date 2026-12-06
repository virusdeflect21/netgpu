# Security notes

## Implemented controls

NetGPU uses TLS 1.2 or newer. A generated certificate is self-signed and the client verifies its exact SHA-256 certificate fingerprint before sending the bearer token. Authentication uses an `Authorization: Bearer` header and constant-time string comparison. Requests and responses disable caching. The server exposes only a small numeric tensor operation allowlist; there is no remote shell, `eval`, Python source execution, or pickle deserialization. Array decoding uses `numpy.load(..., allow_pickle=False)`. Request bytes, array size, tensor rank, tensor count and operation names are bounded/validated. Tensor handles are random and session-scoped.

## Important limitations

The connection string contains the bearer token and certificate pin. Anyone who obtains it can use that server until its token is changed or the server stops. Share it only through a private channel. A currently running server has one bearer secret; there is no user/account management, per-client quota, remote revocation endpoint, audit trail, rate limiting or administrator console. Session separation prevents handle use across client sessions but does not provide OS-level process isolation. Tensor data and GPU memory are not encrypted once inside the server process.

The CLI saves the connection string under the current user's configuration directory so later commands can reuse it. POSIX file permissions are set to owner-only. Windows ACLs are not explicitly hardened by this release; use a private Windows user profile and remove the saved file with `netgpu disconnect` when no longer needed.

The hybrid API retains source arrays and supported expression lineage in the client process so it can replay them locally after a transport failure. These arrays may contain sensitive data and remain in memory until the session/process releases them; do not use hybrid mode with data that should not be retained on the client. This is not a durable checkpoint.

The temporary certificate is written to `~/.netgpu` with its private key restricted to the current user and expires after 30 days. Protect that directory and the machine. To rotate credentials, stop the server and restart it with a new token/certificate; previously issued connection strings then stop working. For public deployment, use a properly managed host and firewall, keep drivers/PyTorch updated, and treat notebooks as ephemeral environments.

Do not expose an arbitrary public port without understanding the risk. Run the service only on a trusted host, use an authorized HTTPS ingress mechanism, and share the connection string privately. Notebook provider usage rules and networking availability are not changed by NetGPU.
