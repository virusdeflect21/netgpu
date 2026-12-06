"""Failover tests against a real TLS NetGPU server (CPU backend; no CUDA here)."""
import ssl, tempfile, threading, unittest
from http.server import ThreadingHTTPServer
import numpy as np
from netgpu.server import ComputeEngine, _Handler, make_certificate, MAX_REQUEST_BYTES
from netgpu.transport import ConnectionInfo, NetGPUConnectionError
from netgpu.hybrid import HybridSession
from netgpu.local import detect, LocalEngine


class Server:
    def __init__(self, tmp, port=0):
        cert, key, self.fp = make_certificate(tmp)
        self.cert, self.key = cert, key
        self.start(port)
    def start(self, port=0):
        self.srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.srv.token = "t" * 48; self.srv.max_request_bytes = MAX_REQUEST_BYTES; self.srv.engine = ComputeEngine()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(str(self.cert), str(self.key))
        self.srv.socket = ctx.wrap_socket(self.srv.socket, server_side=True)
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True); self.t.start()
        self.port = self.srv.server_port
    def stop(self):
        self.srv.shutdown(); self.srv.server_close(); self.t.join(2)
    def code(self):
        return ConnectionInfo(f"https://127.0.0.1:{self.port}", self.srv.token, self.fp).encode()


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.server = Server(self.tmp.name)
    def tearDown(self):
        try: self.server.stop()
        except Exception: pass
        self.tmp.cleanup()

    def sess(self, mode="local_fallback"):
        return HybridSession(self.server.code(), mode=mode, base_delay=0.01, max_delay=0.02, timeout=2)

    def test_detect_reports_real_backend(self):
        info = detect()
        self.assertIn(info["backend"], ("torch-cuda", "torch-cpu", "numpy-cpu"))
        self.assertEqual(LocalEngine().backend, info["backend"])

    def test_remote_execution(self):
        s = self.sess(); a = s.tensor(np.arange(4.0).reshape(2, 2)); b = s.tensor(np.eye(2))
        c = (a @ b + 1).relu()
        self.assertEqual(c.where, "remote")
        np.testing.assert_allclose(c.numpy(), [[1, 2], [3, 4]])

    def test_fallback_when_server_dies_mid_workload(self):
        s = self.sess(); a = s.tensor(np.full((64, 64), 2.0)); h = a @ a
        self.assertEqual(h.where, "remote")
        self.server.stop()
        out = (h + 1).tanh()          # parent lineage replayed locally
        self.assertTrue(out.where.startswith("local"))
        np.testing.assert_allclose(out.numpy(), np.tanh(np.full((64, 64), 257.0)))
        self.assertGreaterEqual(s.health.fallbacks, 1)
        self.assertEqual(s.health.state, "disconnected")

    def test_reconnect_after_server_restart(self):
        s = self.sess(); port = self.server.port
        self.server.stop()
        x = s.tensor(np.ones((70, 70))) * 3
        self.assertTrue(x.where.startswith("local"))
        self.server.start(port)
        self.assertTrue(s.reconnect())
        y = s.tensor(np.ones((70, 70))) * 3
        self.assertEqual(y.where, "remote")
        np.testing.assert_allclose((x + y).numpy(), np.full((70, 70), 6.0))  # mixes local+remote correctly

    def test_remote_max_suspends_instead_of_silently_falling_back(self):
        s = self.sess("remote_max"); self.server.stop()
        with self.assertRaises(NetGPUConnectionError):
            s.tensor(np.ones((80, 80))) * 2

    def test_local_only_never_connects(self):
        s = HybridSession(None, mode="local_only")
        np.testing.assert_allclose((s.tensor([1.0, 2.0]) * 2).numpy(), [2, 4])

    def test_unreachable_at_start_falls_back(self):
        code = self.server.code(); self.server.stop()
        s = HybridSession(code, mode="local_fallback", timeout=1, base_delay=0.01)
        self.assertIsNone(s.client)
        np.testing.assert_allclose((s.tensor(np.eye(3)) @ s.tensor(np.eye(3))).numpy(), np.eye(3))


if __name__ == "__main__": unittest.main()
