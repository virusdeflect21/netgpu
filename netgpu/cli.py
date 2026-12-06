from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from . import connect, disconnect, list_devices, status
from .server import serve


def _config_path() -> Path:
    root = Path(os.environ.get("APPDATA", Path.home() / ".config")) / "netgpu"
    return root / "connection.txt"


def _save_connection(value: str) -> None:
    path = _config_path(); path.parent.mkdir(parents=True, exist_ok=True)
    try: os.chmod(path.parent, 0o700)
    except OSError: pass
    path.write_text(value.strip() + "\n", encoding="utf-8")
    try: os.chmod(path, 0o600)
    except OSError: pass


def _connection_value(explicit: str | None = None) -> str:
    value = explicit or os.environ.get("NETGPU_CONNECTION_STRING")
    path = _config_path()
    if value is None and path.exists(): value = path.read_text(encoding="utf-8").strip()
    if not value: raise RuntimeError("Pass a connection string to 'netgpu connect' or set NETGPU_CONNECTION_STRING")
    return value


def _connected(explicit: str | None = None):
    return connect(_connection_value(explicit))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="netgpu", description="NetGPU remote tensor client and TLS server")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("serve", help="Start a TLS-protected remote compute server")
    p.add_argument("--host", default="0.0.0.0"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--advertised-host", help="Reachable DNS name or IP for the client connection string")
    p.add_argument("--token", help="Optional bearer token; otherwise one is generated")
    p.add_argument("--certfile"); p.add_argument("--keyfile"); p.add_argument("--state-dir")
    p = subs.add_parser("connect", help="Verify and save a connection for this OS user")
    p.add_argument("connection_string")
    subs.add_parser("devices", help="List remote GPU devices")
    subs.add_parser("status", help="Show connection and server status")
    subs.add_parser("disconnect", help="Remove saved connection and disconnect")
    p = subs.add_parser("benchmark", help="Run a simple remote matrix-multiplication benchmark")
    p.add_argument("--size", type=int, default=512); p.add_argument("--repeat", type=int, default=3)
    subs.add_parser("doctor", help="Check optional dependencies and local GPU visibility")
    subs.add_parser("local", help="Show auto-detected local fallback accelerator (JSON)")
    p = subs.add_parser("reconnect", help="Re-verify the saved connection with exponential backoff")
    p.add_argument("--retries", type=int, default=5)
    p = subs.add_parser("run", help="Run a Python script with NetGPU env configured (NETGPU_CONNECTION_STRING, NETGPU_MODE)")
    p.add_argument("--mode", default="local_fallback", choices=["remote_max", "local_fallback", "local_only", "auto"])
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            serve(host=args.host, port=args.port, advertised_host=args.advertised_host, token=args.token, certfile=args.certfile, keyfile=args.keyfile, state_dir=args.state_dir); return 0
        if args.command == "connect":
            c = connect(args.connection_string); _save_connection(args.connection_string)
            try: print(json.dumps({"connected": True, "devices": c.devices()}, indent=2))
            finally: disconnect()
            return 0
        if args.command == "devices":
            _connected()
            try: print(json.dumps(list_devices(), indent=2))
            finally: disconnect()
            return 0
        if args.command == "status":
            _connected()
            try: print(json.dumps(status(), indent=2))
            finally: disconnect()
            return 0
        if args.command == "disconnect":
            disconnect(); path = _config_path()
            try: path.unlink()
            except FileNotFoundError: pass
            print("Saved connection removed"); return 0
        if args.command in ("doctor", "local"):
            from .local import detect
            print(json.dumps({"python": sys.version.split()[0], "local": detect()}, indent=2)); return 0
        if args.command == "reconnect":
            from .hybrid import HybridSession
            sess = HybridSession(_connection_value(), mode="local_fallback", max_retries=args.retries)
            ok = sess.client is not None or sess.reconnect()
            print(json.dumps(sess.status(), indent=2, default=str)); return 0 if ok else 3
        if args.command == "run":
            import os, subprocess
            if not args.cmd: parser.error("run needs a command, e.g. netgpu run python train.py")
            env = dict(os.environ, NETGPU_MODE=args.mode)
            try: env["NETGPU_CONNECTION_STRING"] = _connection_value()
            except Exception: pass
            return subprocess.call(args.cmd, env=env)
        if args.command == "benchmark":
            import time
            import numpy as np
            if not 1 <= args.size <= 4096 or not 1 <= args.repeat <= 100: parser.error("size must be 1..4096 and repeat 1..100")
            c = _connected(); a = c.tensor_from(np.ones((args.size,args.size), dtype=np.float32)); b = c.tensor_from(np.ones((args.size,args.size), dtype=np.float32))
            start=time.perf_counter()
            for _ in range(args.repeat): out=a @ b
            elapsed=time.perf_counter()-start
            try: print(json.dumps({"size":args.size,"repeat":args.repeat,"client_wall_seconds":elapsed,"note":"Includes network round trips; not a native GPU throughput benchmark.","result_first":float(out.numpy()[0,0])},indent=2))
            finally: disconnect()
            return 0
    except Exception as exc:
        print(f"netgpu: {exc}", file=sys.stderr); return 2
    return 0

if __name__ == "__main__": raise SystemExit(main())
