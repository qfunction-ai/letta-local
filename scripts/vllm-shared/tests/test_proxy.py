"""The vLLM proxy, run for real: nginx, TLS from a private authority, and a stand-in for vLLM.

    python3 -m unittest -v tests/test_proxy.py

Needs nginx, openssl and Python 3 only. Every test talks to the running proxy over a socket.
"""

import concurrent.futures as cf
import http.client
import json
import os
import pathlib
import secrets
import signal
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

HERE = pathlib.Path(__file__).resolve().parent.parent / "proxy"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Stub(BaseHTTPRequestHandler):
    """Stands in for vLLM: needs its own key, records what arrives, streams or answers whole."""

    protocol_version = "HTTP/1.1"
    key = ""
    seen: ClassVar[list] = []
    dropped = threading.Event()

    def log_message(self, *a):
        pass

    def _record(self, body=b""):
        Stub.seen.append({"path": self.path, "auth": self.headers.get_all("Authorization"), "body": body, "headers": dict(self.headers)})

    def _json(self, code, obj, more={}):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        for name, value in more.items():
            self.send_header(name, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._record()
        time.sleep(0.2)
        if self.headers.get("Authorization") != f"Bearer {Stub.key}":
            return self._json(401, {"error": "stub: wrong key"})
        self._json(200, {"object": "list", "data": [{"id": "m", "max_model_len": 32768}]})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._record(body)
        if self.headers.get("Authorization") != f"Bearer {Stub.key}":
            return self._json(401, {"error": "stub: wrong key"})
        req = json.loads(body)
        time.sleep(req.get("wait", 0))
        if "waits_and_looks" in req:  # is the caller still there?
            self.connection.settimeout(req["waits_and_looks"])
            try:
                if self.connection.recv(1) == b"":
                    Stub.dropped.set()
            except TimeoutError:
                pass
        if "breaks_off" in req:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return None
        if not req.get("stream"):
            return self._json(
                200, {"choices": [{"message": {"content": "whole"}}]}, {"X-Accel-Redirect": req["redirect"]} if "redirect" in req else {}
            )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for i in range(req.get("chunks", 5)):
                part = f"data: {i}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                self.wfile.flush()
                time.sleep(req.get("gap", 0.2))
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            Stub.dropped.set()


def openssl(*args):
    subprocess.run(["openssl", *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_ca(d, name="ca"):
    openssl(
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:P-256",
        "-nodes",
        "-days",
        "2",
        "-subj",
        f"/CN=test {name}",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
        "-keyout",
        str(d / f"{name}.key"),
        "-out",
        str(d / f"{name}.crt"),
    )


def make_cert(d, out, serial, ca="ca"):
    out.mkdir(exist_ok=True)
    ext = d / "ext"
    ext.write_text(
        "subjectAltName=DNS:localhost,IP:127.0.0.1\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nauthorityKeyIdentifier=keyid\nsubjectKeyIdentifier=hash\n"
    )
    openssl(
        "req",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:P-256",
        "-nodes",
        "-subj",
        "/CN=localhost",
        "-keyout",
        str(out / "server.key"),
        "-out",
        str(d / "csr"),
    )
    openssl(
        "x509",
        "-req",
        "-in",
        str(d / "csr"),
        "-CA",
        str(d / f"{ca}.crt"),
        "-CAkey",
        str(d / f"{ca}.key"),
        "-set_serial",
        str(serial),
        "-days",
        "2",
        "-extfile",
        str(ext),
        "-out",
        str(out / "server.crt"),
    )


class Rig:
    def __init__(self, products="alpha 3 50 127.0.0.1\nbeta 2 50 127.0.0.1\n", upstream=None):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="vllm-proxy-"))
        self.keys = self.dir / "keys"
        self.keys.mkdir()
        self.k = {n: secrets.token_hex(32) for n in ("alpha", "beta", "vllm")}
        for n in ("alpha", "beta"):
            (self.keys / f"{n}.key").write_text(self.k[n] + "\n")
        (self.dir / "vllm").write_text(self.k["vllm"] + "\n")
        (self.dir / "products").write_text(products)
        make_ca(self.dir)
        make_cert(self.dir, self.dir / "tls", 1)
        self.port, self.health = free_port(), free_port()
        self.env = {
            **os.environ,
            "PROXY_PRODUCTS": str(self.dir / "products"),
            "PROXY_KEYS": str(self.keys),
            "PROXY_UPSTREAM_KEY": str(self.dir / "vllm"),
            "PROXY_TLS": str(self.dir / "tls"),
            "PROXY_RUN": str(self.dir / "run"),
            "PROXY_PORT": str(self.port),
            "PROXY_HEALTH_PORT": str(self.health),
            "VLLM_UPSTREAM_HOST": f"127.0.0.1:{upstream}",
        }
        self.log = open(self.dir / "log", "w+")
        self.p = None
        # as in the container. As root, nginx's worker would be another user who can't write a larger body down
        self.who = {"user": 101, "group": 101} if os.getuid() == 0 else {}

    def _hand_over(self):
        if self.who:
            subprocess.run(["chown", "-R", "101:101", str(self.dir)], check=True)

    def start(self):
        self._hand_over()
        self.p = subprocess.Popen([str(HERE / "entrypoint.sh")], env=self.env, stdout=self.log, stderr=subprocess.STDOUT, **self.who)
        for _ in range(100):
            if self.p.poll() is not None:
                return self.p.returncode
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.2).close()
                return None
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("the proxy did not start: " + self.text())

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            self.p.wait(10)

    def text(self):
        return (self.dir / "log").read_text()

    def reload(self):
        out, err = (
            self.dir / "reload.out",
            self.dir / "reload.err",
        )  # files: nginx opens /dev/stdout again, and another user's pipe it can't
        out.write_text("")
        err.write_text("")
        self._hand_over()
        with open(out, "w") as o, open(err, "w") as e:
            r = subprocess.run([str(HERE / "reload.sh")], env=self.env, stdout=o, stderr=e, **self.who)
        r.stdout, r.stderr = out.read_text(), err.read_text()
        time.sleep(0.4)
        return r

    def ctx(self, ca="ca"):
        return ssl.create_default_context(cafile=str(self.dir / f"{ca}.crt"))

    def call(
        self,
        method="POST",
        path="/v1/chat/completions",
        key="alpha",
        body=None,
        headers=None,
        raw_key=None,
        ctx=None,
        timeout=30,
        source=None,
    ):
        c = http.client.HTTPSConnection(
            "localhost", self.port, context=ctx or self.ctx(), timeout=timeout, source_address=source and (source, 0)
        )
        h = dict(headers or {})
        token = raw_key if raw_key is not None else (f"Bearer {self.k[key]}" if key else None)
        if token is not None:
            h["Authorization"] = token
        data = json.dumps(body if body is not None else {}).encode() if method == "POST" else None
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = r.status, r.read(), {k.lower(): v for k, v in r.getheaders()}
        c.close()
        return out


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        cls.stub.daemon_threads = True
        threading.Thread(target=cls.stub.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.stub.shutdown()
        cls.stub.server_close()

    def setUp(self):
        self.r = Rig(upstream=self.stub.server_address[1])
        Stub.key = self.r.k["vllm"]
        Stub.seen = []
        Stub.dropped = threading.Event()
        self.assertIsNone(self.r.start(), "start failed: " + self.r.text())

    def tearDown(self):
        self.r.stop()

    # --- keys -------------------------------------------------------------------------
    def test_each_product_gets_through_with_its_own_key(self):
        for name in ("alpha", "beta"):
            self.assertEqual(self.r.call(key=name)[0], 200)
            self.assertEqual(self.r.call("GET", "/v1/models", key=name)[0], 200)
            self.assertEqual(self.r.call(path="/tokenize", key=name)[0], 200)
            self.assertEqual([s["path"] for s in Stub.seen[-3:]], ["/v1/chat/completions", "/v1/models", "/tokenize"])

    def test_vllm_sees_its_own_key_and_never_a_products(self):
        for method, path in (("POST", "/v1/chat/completions"), ("GET", "/v1/models"), ("POST", "/tokenize")):
            self.r.call(method, path)
            self.assertEqual((Stub.seen[-1]["path"], Stub.seen[-1]["auth"]), (path, [f"Bearer {self.r.k['vllm']}"]))
            self.assertNotIn(self.r.k["alpha"], str(Stub.seen[-1]))

    def test_wrong_keys_are_refused_before_vllm(self):
        good = self.r.k["alpha"]
        for bad in (
            None,
            "",
            "Bearer",
            "Bearer ",
            f"Bearer {self.r.k['vllm']}",
            f"bearer {good}",
            f"Bearer {good.upper()}",
            f"Bearer {good}x",
            f"Bearer x{good}",
            f"Bearer  {good}",
            f"Basic {good}",
            good,
            "Bearer .*",
            f"Bearer {good}, Bearer {good}",
        ):
            if bad == f"Bearer {good.upper()}" and good.upper() == good:
                continue
            for method, path in (("POST", "/v1/chat/completions"), ("GET", "/v1/models"), ("POST", "/tokenize")):
                with self.subTest(path=path, bad=bad and bad.replace(good, "<key>")):
                    status, body, _ = self.r.call(method, path, key=None, raw_key=bad)
                    self.assertEqual(status, 401)
                    self.assertEqual(json.loads(body)["error"]["type"], "unauthorized")
        self.assertEqual(Stub.seen, [], "a refused request reached vLLM")

    def test_cutting_off_one_product_leaves_the_other(self):
        (self.r.dir / "products").write_text("beta 2 50 127.0.0.1\n")
        self.assertEqual(self.r.reload().returncode, 0)
        self.assertEqual(self.r.call(key="alpha")[0], 401)
        self.assertEqual(self.r.call(key="beta")[0], 200)

    def test_a_key_change_has_no_gap(self):
        old, new = self.r.k["alpha"], secrets.token_hex(32)
        (self.r.keys / "alpha.next").write_text(new)
        self.assertEqual(self.r.reload().returncode, 0)
        self.assertEqual(self.r.call(raw_key=f"Bearer {old}")[0], 200)
        self.assertEqual(self.r.call(raw_key=f"Bearer {new}")[0], 200)
        (self.r.keys / "alpha.next").rename(self.r.keys / "alpha.key")
        self.assertEqual(self.r.reload().returncode, 0)
        self.assertEqual(self.r.call(raw_key=f"Bearer {old}")[0], 401)
        self.assertEqual(self.r.call(raw_key=f"Bearer {new}")[0], 200)

    def test_a_key_works_only_from_its_own_products_addresses(self):
        (self.r.dir / "products").write_text("alpha 3 50 127.0.0.1\nbeta 2 50 127.0.0.2,127.0.1.0/24\n")
        self.assertEqual(self.r.reload().returncode, 0)
        for key, source, want in (
            ("alpha", "127.0.0.1", 200),
            ("alpha", "127.0.0.2", 401),
            ("beta", "127.0.0.2", 200),
            ("beta", "127.0.1.9", 200),
            ("beta", "127.0.0.1", 401),
            ("beta", "127.0.2.1", 401),
            (None, "127.0.0.1", 401),
        ):
            with self.subTest(key=key, source=source):
                Stub.seen = []
                status, body, _ = self.r.call(key=key, source=source)
                self.assertEqual(status, want)
                self.assertEqual(len(Stub.seen), int(want == 200))
                if want == 401:
                    self.assertEqual(json.loads(body)["error"]["message"], "a valid key is required")
        self.assertEqual(
            self.r.call(key="alpha", source="127.0.0.2", headers={"X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1"})[0], 401
        )
        time.sleep(0.2)
        self.assertIn('product="alpha" from=127.0.0.2 POST "/v1/chat/completions" 401', self.r.text())

    # --- addresses --------------------------------------------------------------------
    def test_only_three_endpoints_exist(self):
        for method, path in (
            ("GET", "/metrics"),
            ("GET", "/version"),
            ("GET", "/health"),
            ("GET", "/docs"),
            ("GET", "/openapi.json"),
            ("POST", "/v1/completions"),
            ("POST", "/v1/embeddings"),
            ("POST", "/v1/responses"),
            ("GET", "/tokenize"),
            ("POST", "/detokenize"),
            ("POST", "/invocations"),
            ("POST", "/pause"),
            ("POST", "/collective_rpc"),
            ("POST", "/tokenize/"),
            ("POST", "/v1/tokenize"),
            ("GET", "/tokenizer_info"),
            ("POST", "/inference/v1/generate"),
            ("POST", "/v1/load_lora_adapter"),
            ("GET", "/v1/chat/completions"),
            ("POST", "/v1/models"),
            ("DELETE", "/v1/models"),
            ("HEAD", "/v1/models"),
            ("OPTIONS", "/v1/chat/completions"),
            ("POST", "/v1/chat/completions/"),
            ("POST", "//v1/chat/completions"),
            ("GET", "/v1/models/../../metrics"),
            ("GET", "/v1/models/%2e%2e/%2e%2e/metrics"),
            ("GET", "/v1/models%00"),
            ("GET", "/healthz"),
            ("GET", "/"),
        ):
            with self.subTest(method=method, path=path):
                self.assertIn(self.r.call(method, path)[0], (400, 403, 405))
        self.assertEqual(Stub.seen, [], "a refused request reached vLLM")

    def test_an_unknown_caller_learns_nothing_about_addresses(self):
        for path in ("/metrics", "/v1/models", "/nope"):
            self.assertEqual(self.r.call("GET", path, key=None)[0], 401)

    def test_a_query_string_or_an_absolute_target_changes_nothing(self):
        self.assertEqual(self.r.call("GET", "/v1/models?x=../metrics")[0], 200)
        self.assertEqual(self.r.call("GET", "http://localhost/metrics")[0], 403)
        self.assertEqual([s["path"].split("?")[0] for s in Stub.seen], ["/v1/models"])

    # --- encryption -------------------------------------------------------------------
    def test_plain_http_is_refused(self):
        c = http.client.HTTPConnection("127.0.0.1", self.r.port, timeout=5)
        c.request("GET", "/v1/models", headers={"Authorization": f"Bearer {self.r.k['alpha']}"})
        self.assertEqual(c.getresponse().status, 400)
        self.assertEqual(Stub.seen, [])

    def test_a_client_that_doesnt_trust_the_authority_refuses(self):
        make_ca(self.r.dir, "other")
        with self.assertRaises(ssl.SSLCertVerificationError):
            self.r.call(ctx=self.r.ctx("other"))

    def test_old_protocols_are_refused(self):
        ctx = self.r.ctx()
        ctx.set_ciphers("ALL:@SECLEVEL=0")
        ctx.minimum_version = ssl.TLSVersion.TLSv1
        ctx.maximum_version = ssl.TLSVersion.TLSv1_1
        with self.assertRaises((ssl.SSLError, ConnectionError)):
            self.r.call(ctx=ctx)

    def test_a_renewed_certificate_is_served_after_a_reload_without_dropping_a_reply(self):
        def serial():
            with socket.create_connection(("127.0.0.1", self.r.port)) as s, self.r.ctx().wrap_socket(s, server_hostname="localhost") as t:
                return int(t.getpeercert()["serialNumber"], 16)

        self.assertEqual(serial(), 1)
        with cf.ThreadPoolExecutor(1) as ex:
            slow = ex.submit(self.r.call, body={"wait": 3})
            time.sleep(0.5)
            make_cert(self.r.dir, self.r.dir / "tls", 2)
            self.assertEqual(self.r.reload().returncode, 0)
            self.assertEqual(serial(), 2)
            self.assertEqual(slow.result()[0], 200)

    # --- limits -----------------------------------------------------------------------
    def test_one_products_load_never_blocks_the_other(self):
        with cf.ThreadPoolExecutor(8) as ex:
            alpha = [ex.submit(self.r.call, body={"wait": 2}) for _ in range(6)]
            time.sleep(0.7)
            started = time.time()
            self.assertEqual(self.r.call(key="beta")[0], 200)
            self.assertLess(time.time() - started, 1)
            got = [f.result() for f in alpha]
        self.assertEqual(sorted(g[0] for g in got), [200] * 3 + [429] * 3)
        busy = next(g for g in got if g[0] == 429)
        self.assertEqual(busy[2].get("retry-after"), "5")
        self.assertEqual(self.r.call()[0], 200, "the place wasn't given back")

    def test_the_rate_limit_is_per_product(self):
        (self.r.dir / "products").write_text("alpha 50 1 127.0.0.1\nbeta 50 1 127.0.0.1\n")
        self.assertEqual(self.r.reload().returncode, 0)
        codes = [self.r.call()[0] for _ in range(8)]
        self.assertIn(429, codes)
        self.assertEqual(self.r.call(key="beta")[0], 200)

    def test_an_oversized_body_is_refused(self):
        """By its stated length, before it's sent: a client that's still sending might never read the answer."""
        for path, size in (("/v1/chat/completions", 2_200_000), ("/tokenize", 600_000)):
            with self.r.ctx().wrap_socket(socket.create_connection(("127.0.0.1", self.r.port), 5), server_hostname="localhost") as s:
                s.sendall(
                    f"POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {self.r.k['alpha']}\r\nContent-Length: {size}\r\n\r\n".encode()
                )
                answer = http.client.HTTPResponse(s)
                answer.begin()
                self.assertEqual((answer.status, json.loads(answer.read())["error"]["type"]), (413, "too_large"))
        self.assertEqual(Stub.seen, [])
        self.assertEqual(self.r.call(body={"x": "a" * 1_900_000})[0], 200)

    def test_every_refusal_is_json(self):
        for headers, path in (({"X-Long": "a" * 40_000}, "/v1/models"), ({}, "/" + "a" * 40_000)):
            for _ in range(20):
                try:
                    status, body, _ = self.r.call("GET", path, headers=headers)
                    break
                except OSError:  # nginx answers and closes while we're still sending, so the answer can be lost
                    continue
            self.assertEqual((status, json.loads(body)["error"]["type"]), (400, "bad_request"))

    def test_the_list_of_models_is_limited_too(self):
        with cf.ThreadPoolExecutor(12) as ex:
            got = list(ex.map(lambda i: self.r.call("GET", "/v1/models", headers={"X": "wait"})[0], range(12)))
        self.assertIn(429, got)
        self.assertIn(200, got)

    # --- replies ----------------------------------------------------------------------
    def test_a_larger_body_arrives_whole(self):
        """nginx writes it down first when it has more than 16 KB."""
        text = secrets.token_hex(300_000)
        self.assertEqual(self.r.call(body={"text": text})[0], 200)
        self.assertEqual(json.loads(Stub.seen[-1]["body"]), {"text": text})

    def test_counting_tokens_has_smaller_limits_of_its_own(self):
        self.assertEqual(self.r.call(path="/tokenize", body={"prompt": "a" * 500_000})[0], 200)
        self.assertEqual(self.r.call(path="/tokenize", body={"prompt": "a" * 600_000})[0], 413)
        with cf.ThreadPoolExecutor(8) as ex:
            slow = [ex.submit(self.r.call, path="/tokenize", body={"wait": 1.5}) for _ in range(4)]
            time.sleep(0.5)
            self.assertEqual(self.r.call()[0], 200, "counting took the places of the chat")
            self.assertEqual(self.r.call(path="/tokenize", key="beta")[0], 200)
            self.assertEqual(sorted(s.result()[0] for s in slow), [200, 200, 429, 429])

    def test_requests_that_are_only_begun_lock_nobody_out(self):
        """No limit counts them: nginx looks at a request when its headers are there."""
        begun = []
        try:
            for _ in range(1500):
                s = self.r.ctx().wrap_socket(socket.create_connection(("127.0.0.1", self.r.port), 5), server_hostname="localhost")
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n")
                begun.append(s)
            self.assertEqual(self.r.call(key="beta")[0], 200)
            time.sleep(6)
            begun[-1].settimeout(3)
            answer = begun[-1].recv(100)
            self.assertTrue(answer == b"" or b"408" in answer, "it's still held")
        finally:
            for s in begun:
                s.close()

    def test_only_our_own_headers_reach_vllm(self):
        self.r.call(
            headers={
                "X-Forwarded-For": "10.0.0.1",
                "Cookie": "a=b",
                "X-data-parallel-rank": "7",
                "X-Request-Id": "z",
                "Content-Type": "text/plain",
            }
        )
        self.assertEqual({k.lower() for k in Stub.seen[-1]["headers"]}, {"host", "authorization", "content-type", "content-length"})
        self.assertEqual(Stub.seen[-1]["headers"]["Content-Type"], "application/json")

    def test_vllm_cannot_send_the_proxy_somewhere_else(self):
        status, body, _ = self.r.call(body={"redirect": "/v1/models"})
        self.assertEqual((status, len(Stub.seen)), (200, 1))
        self.assertIn(b"whole", body)

    def test_a_stream_arrives_as_it_is_made(self):
        c = http.client.HTTPSConnection("localhost", self.r.port, context=self.r.ctx(), timeout=20)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"stream": True, "chunks": 5, "gap": 0.4}),
            headers={"Authorization": f"Bearer {self.r.k['alpha']}"},
        )
        r = c.getresponse()
        times = []
        while r.readline():
            times.append(time.time())
        self.assertEqual(r.status, 200)
        self.assertGreater(times[-1] - times[0], 1.2, "the stream came in one piece")

    def test_a_caller_that_leaves_stops_the_work_and_frees_its_place(self):
        for _ in range(3):
            c = http.client.HTTPSConnection("localhost", self.r.port, context=self.r.ctx(), timeout=20)
            c.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"stream": True, "chunks": 200, "gap": 0.1}),
                headers={"Authorization": f"Bearer {self.r.k['alpha']}"},
            )
            c.getresponse().readline()
            c.close()
        self.assertTrue(Stub.dropped.wait(5), "vLLM was left generating for nobody")
        time.sleep(0.5)
        self.assertEqual(self.r.call()[0], 200)

    def test_a_failed_model_server_is_one_try_and_a_plain_answer(self):
        self.r.stop()
        rig = Rig(upstream=free_port())
        self.assertIsNone(rig.start())
        try:
            status, body, _ = rig.call()
            self.assertEqual(status, 503)
            self.assertEqual(json.loads(body)["error"]["type"], "unavailable")
        finally:
            rig.stop()

    def test_a_request_that_vllm_broke_off_is_not_repeated(self):
        """It may be the one that broke vLLM. A client may repeat a 503, so this is none."""
        status, body, headers = self.r.call(body={"breaks_off": True})
        self.assertEqual((status, json.loads(body)["error"]["type"], headers.get("x-should-retry")), (504, "broken_off", "false"))
        self.assertEqual(len(Stub.seen), 1)

    def test_a_caller_that_leaves_before_the_first_byte_stops_the_work(self):
        c = http.client.HTTPSConnection("localhost", self.r.port, context=self.r.ctx(), timeout=20)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"waits_and_looks": 5}),
            headers={"Authorization": f"Bearer {self.r.k['alpha']}"},
        )
        time.sleep(0.5)
        c.close()
        self.assertTrue(Stub.dropped.wait(4), "vLLM goes on for nobody")

    def test_the_waiting_times_are_the_ones_we_promise(self):
        """Nobody waits a quarter of an hour in a test, so this one reads the file."""
        text = (self.r.dir / "run" / "nginx.conf").read_text()
        chat = text[text.index("location = /v1/chat/completions {") :]
        chat = chat[: chat.index("}\n\n")]
        self.assertIn("proxy_read_timeout 900s;", chat)
        self.assertEqual(text.count("proxy_next_upstream off;"), 3)
        self.assertIn("worker_shutdown_timeout 900s;", text)
        self.assertIn("error_page 504 = @too_slow;", text)

    def test_two_reloads_at_once_lock_nobody_out(self):
        for _ in range(4):
            both = [
                subprocess.Popen(
                    [str(HERE / "reload.sh")], env=self.r.env, stdout=open(self.r.dir / f"o{i}", "w"), stderr=subprocess.STDOUT
                )
                for i in range(3)
            ]
            self.assertEqual([p.wait() for p in both], [0, 0, 0])
            self.assertEqual([self.r.call(key=k)[0] for k in ("alpha", "beta")], [200, 200])
            for f in ("keys.map", "where.map", "zones.conf", "limits.conf", "tokenize_limits.conf", "upstream_auth.conf"):
                self.assertTrue((self.r.dir / "run" / f).read_text().strip(), f"{f} is empty")

    # --- secrecy ----------------------------------------------------------------------
    def test_no_key_query_or_body_is_ever_logged(self):
        self.r.call(body={"secret": "BODY-MARKER"})
        self.r.call("GET", "/v1/models?token=QUERY-MARKER")
        self.r.call(raw_key="Bearer WRONGKEYMARKER")
        self.r.call("GET", "/metrics")
        self.r.call("GET", "/" + self.r.k["alpha"])  # somebody types a key into the address
        self.r.call("GET", "/" + self.r.k["alpha"], key=None)
        self.r.call("GET", "/", headers={"User-Agent": self.r.k["beta"], "Referer": self.r.k["beta"]})
        self.r.reload()
        time.sleep(0.3)
        log = self.r.text()
        for marker in (*self.r.k.values(), "BODY-MARKER", "QUERY-MARKER", "WRONGKEYMARKER"):
            self.assertNotIn(marker, log)
        self.assertIn('product="alpha" from=127.0.0.1 POST "/v1/chat/completions" 200', log)

    def test_the_rendered_files_are_private_and_leave_no_copy_of_the_keys(self):
        self.r.reload()
        for f in (self.r.dir / "run").iterdir():
            if f.is_file() and f.name != "nginx.pid":
                self.assertEqual(f.stat().st_mode & 0o077, 0, f.name)
        for f in [self.r.dir / "run" / ".seen", *(self.r.dir / "run.new").glob("*")]:
            if f.is_file():
                for key in self.r.k.values():
                    self.assertNotIn(key, f.read_text(), f.name)

    def test_a_failure_logs_no_query_either(self):
        """nginx writes the whole address into its own error log: when a limit is reached, and when vLLM is away."""
        with cf.ThreadPoolExecutor(12) as ex:
            got = {
                a[0] for a in ex.map(lambda i: self.r.call(path="/v1/chat/completions?token=QUERY-MARKER", body={"wait": 0.3}), range(12))
            }
        self.assertIn(429, got)
        rig = Rig(upstream=free_port())
        try:
            self.assertIsNone(rig.start())
            self.assertEqual(rig.call(path="/v1/chat/completions?token=QUERY-MARKER")[0], 503)
            time.sleep(0.2)
            self.assertNotIn("QUERY-MARKER", rig.text() + self.r.text())
            self.assertIn('POST "/v1/chat/completions" 503', rig.text())
        finally:
            rig.stop()

    def test_no_key_is_on_a_command_line(self):
        """Every user of the machine can read those. The shell says each command that it starts."""
        found = []
        for _ in range(3):  # both sides of a pipe write into the same trace, and now and then into the same line
            out = subprocess.run(
                ["sh", "-x", str(HERE / "render.sh"), str(self.r.dir / "trace")], env=self.r.env, capture_output=True, text=True
            ).stderr
            started = [
                line
                for line in out.splitlines()
                if line.lstrip("+ ").split(" ")[0] in ("grep", "sed", "tr", "cat", "mkdir", "dirname", "df")
            ]
            self.assertGreater(len(started), 5, out)
            found.append(any(key in line for line in started for key in self.r.k.values()))
        self.assertFalse(all(found))

    # --- fail closed ------------------------------------------------------------------
    def test_a_bad_reload_keeps_the_running_configuration(self):
        for name, change in {
            "weak key": lambda: (self.r.keys / "alpha.key").write_text("short"),
            "missing certificate": lambda: (self.r.dir / "tls" / "server.crt").write_text(""),
            "certificate and key don't match": lambda: self._mismatch(),
        }.items():
            with self.subTest(name):
                keep = {
                    f: f.read_bytes() for f in (self.r.keys / "alpha.key", self.r.dir / "tls/server.crt", self.r.dir / "tls/server.key")
                }
                change()
                res = self.r.reload()
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("unchanged", res.stderr)
                self.assertNotIn(self.r.k["beta"], res.stdout + res.stderr)
                self.assertEqual(self.r.call()[0], 200)
                for f in (self.r.dir / "run.new").glob("*"):
                    if f.is_file():
                        self.assertFalse([k for k in self.r.k.values() if k in f.read_text()], f"{f.name} still holds a key")
                for f, b in keep.items():
                    f.write_bytes(b)

    def _mismatch(self):
        openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(self.r.dir / "tls" / "server.key"))

    def test_it_refuses_to_start_on_a_bad_setup(self):
        good = secrets.token_hex(32)
        cases = {
            "no product list": lambda r: (r.dir / "products").write_text(""),
            "only comments": lambda r: (r.dir / "products").write_text("# none\n"),
            "no key file": lambda r: (r.keys / "beta.key").unlink(),
            "empty key": lambda r: (r.keys / "beta.key").write_text(""),
            "short key": lambda r: (r.keys / "beta.key").write_text("a" * 31),
            "long key": lambda r: (r.keys / "beta.key").write_text("a" * 97),
            "key with a regex": lambda r: (r.keys / "beta.key").write_text(".*" + good),
            "key with a quote": lambda r: (r.keys / "beta.key").write_text(good + '";'),
            "key on two lines": lambda r: (r.keys / "beta.key").write_text(good + "\n" + good),
            "one key for two products": lambda r: (r.keys / "beta.key").write_text(r.k["alpha"]),
            "a product with vLLM's key": lambda r: (r.keys / "beta.key").write_text(r.k["vllm"]),
            "a next key that repeats the old one": lambda r: (r.keys / "beta.next").write_text(r.k["beta"]),
            "empty next key": lambda r: (r.keys / "beta.next").write_text(""),
            "product listed twice": lambda r: (r.dir / "products").write_text("alpha 1 1 127.0.0.1\nalpha 2 2 127.0.0.1\n"),
            "no limit": lambda r: (r.dir / "products").write_text("alpha\n"),
            "zero limit": lambda r: (r.dir / "products").write_text("alpha 0 5 127.0.0.1\n"),
            "limit that isn't a number": lambda r: (r.dir / "products").write_text("alpha many 5 127.0.0.1\n"),
            "a limit that is too high": lambda r: (r.dir / "products").write_text("alpha 1001 5 127.0.0.1\n"),
            "a name that is too long": lambda r: (r.dir / "products").write_text("a" * 33 + " 1 1 127.0.0.1\n"),
            "every address, written oddly": lambda r: (r.dir / "products").write_text("alpha 1 1 0.0.0.0/00\n"),
            "no address": lambda r: (r.dir / "products").write_text("alpha 1 1\n"),
            "every address": lambda r: (r.dir / "products").write_text("alpha 1 1 0.0.0.0/0\n"),
            "every address in two halves": lambda r: (r.dir / "products").write_text("alpha 1 1 0.0.0.0/1,128.0.0.0/1\n"),
            "half of IPv6": lambda r: (r.dir / "products").write_text("alpha 1 1 10.0.0.1,8000::/1\n"),
            "a large part of IPv6": lambda r: (r.dir / "products").write_text("alpha 1 1 2001::/12\n"),
            "a key where the name belongs": lambda r: (r.dir / "products").write_text(r.k["alpha"] + " 1 1 127.0.0.1\n"),
            "more requests at once than the temporary folder can hold": lambda r: (r.dir / "products").write_text(
                "\n".join(f"p{i} 1000 1 127.0.0.1" for i in range(600)) + "\n"
            ),
            "every IPv6 address": lambda r: (r.dir / "products").write_text("alpha 1 1 10.0.0.1,::/0\n"),
            "empty address": lambda r: (r.dir / "products").write_text("alpha 1 1 10.0.0.1,,10.0.0.2\n"),
            "a host name as address": lambda r: (r.dir / "products").write_text("alpha 1 1 server.example\n"),
            "an address that isn't one": lambda r: (r.dir / "products").write_text("alpha 1 1 999.1.1.1\n"),
            "config text as address": lambda r: (r.dir / "products").write_text("alpha 1 1 10.0.0.1;}\n"),
            "name with a path": lambda r: (r.dir / "products").write_text("../x 1 1 127.0.0.1\n"),
            "name with config text": lambda r: (r.dir / "products").write_text("a;b 1 1 127.0.0.1\n"),
            "no certificate": lambda r: (r.dir / "tls" / "server.crt").unlink(),
            "no private key": lambda r: (r.dir / "tls" / "server.key").unlink(),
        }
        for name, change in cases.items():
            with self.subTest(name):
                r = Rig(upstream=1)
                change(r)
                try:
                    self.assertNotIn(r.start(), (None, 0), "it started")
                finally:
                    r.stop()
                for key in r.k.values():
                    self.assertNotIn(key, r.text())

    def test_it_says_what_is_wrong(self):
        for products, words in {
            "a" * 33 + " 1 1 127.0.0.1\n": "longer than 32",
            "".join(f"p{i} 1000 1 127.0.0.1\n" for i in range(600)): "temporary folder",
        }.items():
            r = Rig(products=products, upstream=1)
            for i in range(600):
                (r.keys / f"p{i}.key").write_text(secrets.token_hex(32))
            (r.keys / ("a" * 33 + ".key")).write_text(secrets.token_hex(32))
            try:
                self.assertNotIn(r.start(), (None, 0))
                self.assertIn(words, r.text())
            finally:
                r.stop()

    def test_the_health_check_answers_only_on_loopback(self):
        c = http.client.HTTPConnection("127.0.0.1", self.r.health, timeout=5)
        c.request("GET", "/healthz")
        self.assertEqual(c.getresponse().status, 200)
        self.assertIn(f"listen 127.0.0.1:{self.r.health};", (self.r.dir / "run" / "nginx.conf").read_text())


if __name__ == "__main__":
    unittest.main()
