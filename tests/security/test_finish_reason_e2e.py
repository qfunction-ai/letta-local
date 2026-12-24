"""The finish reason and the usage reach the loop, from a real stream.

RED on the pre-1a tree by assertion: no streaming interface but the
Responses API's passed on why the model stopped, so the loop could not
tell a complete answer from one that was cut at the limit.

These tests run against the fake vLLM: a real server, on loopback,
that writes down every request it gets and can answer the way a model
server answers. The interface is driven with the real stream the
server sends.
"""

import asyncio
import json
import pathlib
import socket
import subprocess
import sys
import time

import pytest

FAKE = pathlib.Path(__file__).resolve().parents[1] / "helpers" / "fake_vllm.py"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakeVLLM:
    """The fake vLLM, running."""

    def __init__(self, tmp_path):
        self.port = _free_port()
        self.log = tmp_path / "fake_vllm.jsonl"
        self.proc = subprocess.Popen(
            [sys.executable, str(FAKE), str(self.port), str(self.log)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.base = f"http://127.0.0.1:{self.port}"
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.fail("the fake vLLM did not start")

    def ctl(self, **state):
        import urllib.request

        body = json.dumps(state).encode()
        req = urllib.request.Request(f"{self.base}/ctl", data=body, method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class _TheStream:
    """The real stream the fake vLLM sends, as the interface's stream."""

    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        # The SDK's own streaming parser, which is what the server uses:
        # it takes the reason as it comes, so a provider's own word
        # (abort, error, repetition) reaches the interface.
        from openai._models import construct_type
        from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

        async for raw in self._resp.content:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :].strip()
            if payload == "[DONE]":
                break
            yield construct_type(value=json.loads(payload), type_=ChatCompletionChunk)


def _the_body():
    return {"model": "gemma-4-12b", "messages": [{"role": "user", "content": "ping"}], "stream": True}


class TestTheReasonReachesTheLoop:
    """The interface hands the reason and the usage to the loop."""

    def _interface(self):
        from letta.interfaces.openai_streaming_interface import OpenAIStreamingInterface

        return OpenAIStreamingInterface()

    def _run(self, interface, port):
        """The interface reads the stream the server sends."""

        async def _go():
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=_the_body()) as resp:
                    resp.raise_for_status()
                    async for _ in interface.process(_TheStream(resp)):
                        pass

        asyncio.run(_go())

    def test_a_cut_off_stream_gives_the_reason_and_the_usage(self, tmp_path):
        """A stream that was cut at the limit: the reason is "length"
        and the usage is the provider's."""
        fake = _FakeVLLM(tmp_path)
        try:
            fake.ctl(queue=[{"text": "The answer was cut", "finish": "length"}])
            interface = self._interface()
            self._run(interface, fake.port)
            assert interface.finish_reason == "length"
            assert interface.input_tokens > 0
            assert interface.output_tokens > 0
        finally:
            fake.close()

    def test_a_complete_stream_gives_stop(self, tmp_path):
        """A complete answer: the reason is "stop", and the usage is
        there too."""
        fake = _FakeVLLM(tmp_path)
        try:
            fake.ctl(queue=[{"text": "A complete answer."}])
            interface = self._interface()
            self._run(interface, fake.port)
            assert interface.finish_reason == "stop"
            assert interface.input_tokens > 0
        finally:
            fake.close()

    def test_a_server_that_sends_null_as_the_reason_works_as_today(self, tmp_path):
        """A server that says nothing about why it stopped: the answer
        is still read, and the reason is not set."""
        fake = _FakeVLLM(tmp_path)
        try:
            fake.ctl(queue=[{"text": "An answer.", "finish": None}])
            interface = self._interface()
            self._run(interface, fake.port)
            assert interface.finish_reason is None
        finally:
            fake.close()

    def test_an_answer_without_usage_is_still_read(self, tmp_path):
        """An answer that comes without usage: the answer is read, and
        the reason is there."""
        fake = _FakeVLLM(tmp_path)
        try:
            fake.ctl(queue=[{"text": "An answer.", "usage": None, "with_usage": False}])
            interface = self._interface()
            self._run(interface, fake.port)
            assert interface.finish_reason == "stop"
        finally:
            fake.close()

    def test_the_other_ways_to_stop_early_keep_their_name(self, tmp_path):
        """abort, error and repetition keep the provider's name."""
        for reason in ("abort", "error", "repetition"):
            fake = _FakeVLLM(tmp_path)
            try:
                fake.ctl(queue=[{"text": "An answer.", "finish": reason}])
                interface = self._interface()
                self._run(interface, fake.port)
                assert interface.finish_reason == reason, f"{reason} did not survive"
            finally:
                fake.close()
