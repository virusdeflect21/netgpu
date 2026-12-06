"""Minimal HTTPS transport with token authentication and certificate pinning."""
from __future__ import annotations
import base64
import hashlib
import http.client
import json
import socket
import ssl
from dataclasses import dataclass
from urllib.parse import urlsplit


class NetGPUError(RuntimeError): pass
class NetGPUConnectionError(NetGPUError): pass
class RemoteError(NetGPUError): pass


@dataclass(frozen=True)
class ConnectionInfo:
    url: str
    token: str
    fingerprint: str

    @classmethod
    def parse(cls, value: str) -> "ConnectionInfo":
        if not value.startswith("ngpu1:"):
            raise ValueError("Expected an ngpu1: connection string")
        try:
            raw = base64.urlsafe_b64decode(value[6:] + "=" * (-len(value[6:]) % 4))
            obj = json.loads(raw)
            info = cls(obj["url"].rstrip("/"), obj["token"], obj["fingerprint"].replace(":", "").lower())
        except Exception as exc:
            raise ValueError("Malformed NetGPU connection string") from exc
        parts = urlsplit(info.url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("Connection URL must be an https URL without embedded credentials")
        if len(info.token) < 32 or len(info.fingerprint) != 64:
            raise ValueError("Invalid token or TLS certificate fingerprint")
        try: bytes.fromhex(info.fingerprint)
        except ValueError as exc: raise ValueError("TLS fingerprint must be hexadecimal") from exc
        return info

    def encode(self) -> str:
        payload = json.dumps({"url": self.url, "token": self.token, "fingerprint": self.fingerprint}, separators=(",", ":")).encode()
        return "ngpu1:" + base64.urlsafe_b64encode(payload).decode().rstrip("=")


def request(connection: ConnectionInfo, payload: dict, *, timeout: float = 30.0) -> dict:
    parts = urlsplit(connection.url)
    host = parts.hostname
    port = parts.port or 443
    path = (parts.path.rstrip("/") + "/v1/call")
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl._create_unverified_context())
    try:
        conn.connect()
        cert = conn.sock.getpeercert(binary_form=True)
        actual = hashlib.sha256(cert).hexdigest()
        if actual != connection.fingerprint:
            raise NetGPUConnectionError("TLS certificate fingerprint mismatch; refusing connection")
        conn.request("POST", path, body=body, headers={"Authorization": "Bearer " + connection.token, "Content-Type": "application/json", "Accept": "application/json"})
        response = conn.getresponse()
        raw = response.read(64 * 1024 * 1024 + 1)
        if len(raw) > 64 * 1024 * 1024:
            raise RemoteError("Server response exceeded the client limit")
        try: result = json.loads(raw)
        except Exception as exc: raise RemoteError(f"Invalid server response (HTTP {response.status})") from exc
        if response.status != 200 or not result.get("ok"):
            error = result.get("error", {})
            raise RemoteError(f"{error.get('code', 'remote_error')}: {error.get('message', 'Remote request failed')}")
        return result["result"]
    except (RemoteError, NetGPUConnectionError):
        raise
    except (OSError, ssl.SSLError, http.client.HTTPException, socket.timeout) as exc:
        raise NetGPUConnectionError(f"Could not reach NetGPU server: {exc}") from exc
    finally:
        conn.close()
