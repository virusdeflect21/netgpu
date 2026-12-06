import base64
import io
import json
import os
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from http.server import ThreadingHTTPServer

import numpy as np

from netgpu.server import ComputeEngine, _Handler, make_certificate, MAX_REQUEST_BYTES
from netgpu.transport import ConnectionInfo, request, RemoteError, NetGPUConnectionError
from netgpu import Client


class EngineTests(unittest.TestCase):
    def setUp(self): self.engine = ComputeEngine()
    def call(self, op, sid=None, **kw): return self.engine.handle({"request_id": uuid.uuid4().hex, "session_id": sid or "a"*32, "op": op, **kw})
    def test_real_array_ops(self):
        raw=io.BytesIO(); np.save(raw, np.array([[1,2],[3,4]], dtype=np.float32), allow_pickle=False)
        a=self.call("tensor.create", data=base64.b64encode(raw.getvalue()).decode(), device=0)
        raw=io.BytesIO(); np.save(raw, np.eye(2,dtype=np.float32), allow_pickle=False)
        b=self.call("tensor.create", data=base64.b64encode(raw.getvalue()).decode(), device=0)
        c=self.call("tensor.matmul", a=a["handle"], b=b["handle"])
        data=self.call("tensor.get", handle=c["handle"])["data"]
        result=np.load(io.BytesIO(base64.b64decode(data)),allow_pickle=False)
        np.testing.assert_allclose(result, [[1,2],[3,4]])
    def test_session_isolation(self):
        raw=io.BytesIO(); np.save(raw, np.array([1],dtype=np.int32),allow_pickle=False)
        t=self.call("tensor.create",data=base64.b64encode(raw.getvalue()).decode())
        with self.assertRaisesRegex(ValueError,"unauthorized"):
            self.call("tensor.get",sid="b"*32,handle=t["handle"])
    def test_same_request_id_replays_same_result(self):
        payload={"request_id":"fixed","session_id":"a"*32,"op":"tensor.zeros","shape":[2],"dtype":"float32"}
        self.assertEqual(self.engine.handle(payload),self.engine.handle(payload))
        self.assertEqual(len(self.engine._tensors),1)
    def test_session_close_only_clears_own_tensors(self):
        for sid in ("a"*32,"b"*32):
            self.engine.handle({"request_id":uuid.uuid4().hex,"session_id":sid,"op":"tensor.zeros","shape":[1]})
        self.engine.handle({"request_id":"closing","session_id":"a"*32,"op":"session.close"})
        self.assertEqual(set(self.engine._tensor_sessions.values()),{"b"*32})
    def test_unsafe_payload_rejected(self):
        bad=base64.b64encode(b"not an npy payload").decode()
        with self.assertRaisesRegex(ValueError,"safe tensor"):
            self.call("tensor.create",data=bad)
    def test_unknown_operation_rejected(self):
        with self.assertRaisesRegex(ValueError,"unsupported"):
            self.call("python.exec",code="anything")
    def test_oversized_result_rejected_before_allocation(self):
        engine=ComputeEngine(max_tensor_bytes=16)
        raw=io.BytesIO(); np.save(raw,np.array([1,2,3],dtype=np.int32),allow_pickle=False)
        created=engine.handle({"request_id":"create","session_id":"a"*32,"op":"tensor.create","device":0,"data":base64.b64encode(raw.getvalue()).decode()})
        with self.assertRaisesRegex(ValueError,"output exceeds"):
            engine.handle({"request_id":"divide","session_id":"a"*32,"op":"tensor.div","a":created["handle"],"scalar":2})


class HttpsIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        cert,key,fingerprint=make_certificate(self.tmp.name)
        self.server=ThreadingHTTPServer(("127.0.0.1",0),_Handler)
        self.server.token="t"*48; self.server.max_request_bytes=MAX_REQUEST_BYTES; self.server.engine=ComputeEngine()
        import ssl
        ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.minimum_version=ssl.TLSVersion.TLSv1_2; ctx.load_cert_chain(str(cert),str(key))
        self.server.socket=ctx.wrap_socket(self.server.socket,server_side=True)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True); self.thread.start()
        self.info=ConnectionInfo(f"https://127.0.0.1:{self.server.server_port}",self.server.token,fingerprint)
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2); self.tmp.cleanup()
    def test_client_end_to_end_pinned_tls(self):
        client=Client(self.info)
        a=client.tensor_from(np.array([[1,2],[3,4]],dtype=np.float32))
        b=client.tensor_from(np.eye(2,dtype=np.float32))
        c=(a @ b + 1).relu()
        np.testing.assert_allclose(c.numpy(),[[2,3],[4,5]])
        self.assertTrue(client.devices())
        client.close()
    def test_bad_fingerprint_fails_closed(self):
        wrong=ConnectionInfo(self.info.url,self.info.token,"0"*64)
        with self.assertRaises(NetGPUConnectionError): request(wrong,{"session_id":"a"*32,"request_id":"r","op":"devices"})
    def test_bad_auth_fails(self):
        wrong=ConnectionInfo(self.info.url,"x"*48,self.info.fingerprint)
        with self.assertRaises(RemoteError): request(wrong,{"session_id":"a"*32,"request_id":"r","op":"devices"})
    def test_connection_string_roundtrip(self):
        self.assertEqual(ConnectionInfo.parse(self.info.encode()),self.info)

if __name__ == "__main__": unittest.main()
