"""A fake vLLM server, for the tests. Loopback only.

It writes down every request it gets, and it can do everything the
plan asks of it: refuse a field, refuse a value of a field, refuse a
prompt that is too long, wait before the first piece, drip the answer
out, cut an answer off, break in the middle, answer 503, redirect,
and notice when the caller hangs up.

usage: fake_vllm.py PORT LOGFILE
POST /ctl changes the control state (a JSON object, merged into STATE)
"""

import asyncio
import itertools
import json
import re
import sys
import time

STATE = {
    "model": "gemma-4-12b",
    "models": None,  # a list of names; None means only "model"
    "probe": "native",  # native | no | 503 | cut | hang | 400tool | redirect
    "probe_delay": 0,
    "by": {},
    "queue": [],  # answers for the next non-probe requests, one each
    "default": {"text": "The answer."},
    "refuse": [],  # field names: a request that has one gets a 400
    "refuse_text": "chat_template is not supported for Mistral tokenizers.",
    "max_prompt_chars": None,  # a longer prompt gets vLLM's 400
    "window": 32768,
}

LOG = open(sys.argv[2], "a")
N = itertools.count(1)
OPEN = set()


def log(**k):
    LOG.write(json.dumps(k, ensure_ascii=False) + "\n")
    LOG.flush()


def http(code, body, extra=""):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return (f"HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n{extra}\r\n").encode() + raw


def err(code, text):
    return http(code, {"error": {"message": text, "type": "BadRequestError", "param": None, "code": code}})


async def handle(reader, writer):
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            _method, path, _ = lines[0].split(" ", 2)
            hdr = {line.split(":", 1)[0].lower(): line.split(":", 1)[1].strip() for line in lines[1:] if ":" in line}
            raw = await reader.readexactly(int(hdr.get("content-length") or 0))
            if path == "/ctl":
                c = json.loads(raw or b"{}")
                STATE["by"].update(c.pop("by", {}))
                STATE.update(c)
                writer.write(http(200, {"ok": True, "open": len(OPEN)}))
                await writer.drain()
                continue
            if path.endswith("/models"):
                names = STATE["models"] or [STATE["model"]]
                writer.write(
                    http(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": m, "object": "model", "owned_by": "vllm", "root": m, "max_model_len": STATE["window"]} for m in names],
                        },
                    )
                )
                await writer.drain()
                continue
            keep = await completion(reader, writer, path, hdr, raw)
            if not keep:
                return
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def completion(reader, writer, path, hdr, raw):
    n, t0 = next(N), time.time()
    try:
        b = json.loads(raw or b"{}")
    except ValueError:
        b = {"_raw": raw[:200].decode("latin-1")}
    probe = any((t.get("function") or {}).get("name") == "echo" for t in b.get("tools") or [])
    log(
        n=n,
        t=t0,
        path=path,
        probe=probe,
        stream=bool(b.get("stream")),
        retry=hdr.get("x-stainless-retry-count"),
        key=(re.findall(r"#([\w-]+)", raw.decode("utf-8", "replace")) or [None])[-1],
        timeout=hdr.get("x-stainless-read-timeout"),
        ua=hdr.get("user-agent"),
        auth=hdr.get("authorization"),
        body=b,
    )
    OPEN.add(n)
    gone = asyncio.Event()

    async def watch():
        try:
            d = await reader.read(1)
            if d == b"":
                gone.set()
        except (ConnectionError, OSError):
            gone.set()

    w = asyncio.create_task(watch())

    async def pause(s):
        """True if the caller hung up while we waited."""
        if s <= 0:
            return gone.is_set()
        try:
            await asyncio.wait_for(gone.wait(), s)
            return True
        except asyncio.TimeoutError:
            return False

    def end(ev, **k):
        OPEN.discard(n)
        log(n=n, ev=ev, after=round(time.time() - t0, 2), **k)

    try:
        # ---- the checks that vLLM makes before it answers
        for f in STATE["refuse"]:
            if b.get(f) is not None:
                writer.write(err(400, STATE["refuse_text"]))
                await writer.drain()
                end("refused", field=f)
                return False
        if STATE.get("levels") and b.get("reasoning_effort") is not None and b["reasoning_effort"] not in STATE["levels"]:
            writer.write(
                err(
                    400,
                    f"reasoning_effort={b['reasoning_effort']!r} is not supported by Harmony. Supported values are: high, medium, low.",
                )
            )
            await writer.drain()
            end("refused", field="reasoning_effort")
            return False
        size = sum(len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) for m in b.get("messages") or [])
        if STATE["max_prompt_chars"] and size > STATE["max_prompt_chars"]:
            writer.write(
                err(
                    400,
                    f"This model's maximum context length is {STATE['window']} tokens. However, you requested {size // 4} tokens in the messages. Please reduce the length of the messages.",
                )
            )
            await writer.drain()
            end("too long")
            return False
        for t in b.get("tools") or []:
            if (((t.get("function") or {}).get("parameters") or {}).get("type")) not in (None, "object"):
                writer.write(err(400, "Invalid JSON schema for the tool parameters"))
                await writer.drain()
                end("bad schema")
                return False
        if probe:
            if await pause(STATE["probe_delay"]):
                end("caller hung up")
                return False
            p = STATE["probe"]
            if p == "503":
                writer.write(err(503, "The model is loading"))
                await writer.drain()
                end("503")
                return False
            if p == "400tool":
                writer.write(err(400, '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'))
                await writer.drain()
                end("400")
                return False
            if p == "redirect":
                writer.write(http(307, {}, extra=f"Location: {STATE['redirect_to']}\r\n"))
                await writer.drain()
                end("redirected")
                return False
            if p == "hang":
                await gone.wait()
                end("caller hung up")
                return False
            a = {
                "native": {"calls": [{"name": "echo", "args": '{"text": "test"}'}]},
                "no": {"text": "test"},
                "cut": {"reasoning": "I should", "text": None, "finish": "length"},
            }[p]
        else:
            # an answer kept for one conversation: the key stands in a user message as #key
            keys = re.findall(r"#([\w-]+)", " ".join(str(m.get("content")) for m in b.get("messages") or [] if m.get("role") == "user"))
            mine = next((STATE["by"][k] for k in reversed(keys) if STATE["by"].get(k)), None)
            a = mine.pop(0) if mine else STATE["queue"].pop(0) if STATE["queue"] else STATE["default"]
        if await pause(a.get("wait", 0)):
            end("caller hung up")
            return False
        if a.get("status", 200) != 200:
            writer.write(err(a["status"], a.get("error", "x")))
            await writer.drain()
            end("status", status=a["status"])
            return False
        calls = a.get("calls") or []
        # The finish reason of the answer. `null` and an empty text are
        # two of the ways to say "I did not say why I stopped"; `abort`,
        # `error` and `repetition` are vLLM's own ways to stop early.
        fin = a["finish"] if "finish" in a else ("tool_calls" if calls else "stop")
        rf = a.get("reasoning_field", "reasoning_content")
        # The usage of the answer. An answer may come without it.
        u = a.get("usage") if "usage" in a else None
        if u is None:
            u = {
                "prompt_tokens": max(size // 4, 1),
                "completion_tokens": 20,
                "total_tokens": max(size // 4, 1) + 20,
            }
        ids = [c.get("id") or f"chatcmpl-tool-{n:08x}{i:02x}" for i, c in enumerate(calls)]
        if not b.get("stream"):
            msg = {
                "role": "assistant",
                "content": a.get("text"),
                "refusal": None,
                rf: a.get("reasoning"),
                "tool_calls": [
                    {"id": ids[i], "type": "function", "function": {"name": c["name"], "arguments": c["args"]}} for i, c in enumerate(calls)
                ],
            }
            body = json.dumps(
                {
                    "id": f"chatcmpl-{n}",
                    "object": "chat.completion",
                    "created": int(t0),
                    "model": b.get("model"),
                    "choices": [{"index": 0, "message": msg, "finish_reason": fin, "logprobs": None}],
                    "usage": u,
                }
            ).encode()
            if a.get("slow_body"):
                # the head comes at once, the body one byte at a time
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode())
                for i in range(len(body)):
                    writer.write(body[i : i + 1])
                    await writer.drain()
                    if await pause(a["slow_body"]):
                        end("caller hung up", sent=i)
                        return False
                end("finished")
                return False
            writer.write(http(200, body))
            await writer.drain()
            end("finished")
            return False
        # ---- streaming
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        sent = 0

        async def ev(delta=None, finish=None, usage=None, raw_text=None):
            nonlocal sent
            d = (
                raw_text
                if raw_text is not None
                else json.dumps(
                    {
                        "id": f"chatcmpl-{n}",
                        "object": "chat.completion.chunk",
                        "created": int(t0),
                        "model": b.get("model"),
                        "choices": [] if usage else [{"index": 0, "delta": delta or {}, "finish_reason": finish, "logprobs": None}],
                        **({"usage": usage} if usage else {}),
                    },
                    ensure_ascii=False,
                )
            )
            line = f"data: {d}\n\n".encode()
            writer.write(f"{len(line):x}\r\n".encode() + line + b"\r\n")
            await writer.drain()
            sent += 1
            return await pause(a.get("gap", 0))

        size_c = a.get("chunk", 6)
        # chunk = number of characters, or "words": one word, blank or sign at a time, like a model's tokens
        parts = (
            (lambda s: re.findall(r"\w+|\s+|[^\w\s]", s))
            if size_c == "words"
            else (lambda s: [s[i : i + size_c] for i in range(0, len(s), size_c)])
        )
        if await ev({"role": "assistant", "content": ""}):
            end("caller hung up", sent=sent)
            return False
        for kind, val in ((rf, a.get("reasoning")), ("content", a.get("text"))):
            for p in parts(val or ""):
                if await ev({kind: p}):
                    end("caller hung up", sent=sent)
                    return False
        k = 0
        while a.get("endless"):
            k += 1
            if await ev({a["endless"]: a.get("endless_text", "word ")}):
                end("caller hung up", sent=sent)
                return False
            if a.get("endless_max") and k >= a["endless_max"]:
                break
        for i, c in enumerate(calls):
            if await ev({"tool_calls": [{"index": i, "id": ids[i], "type": "function", "function": {"name": c["name"], "arguments": ""}}]}):
                end("caller hung up", sent=sent)
                return False
            for p in c.get("pieces") or parts(c["args"]):
                if await ev({"tool_calls": [{"index": i, "function": {"arguments": p}}]}):
                    end("caller hung up", sent=sent)
                    return False
        how = a.get("end", "normal")
        if how == "abort":  # the connection breaks
            writer.transport.abort()
            end("we broke off")
            return False
        if how == "error":  # vLLM's error event in the middle
            await ev(raw_text=json.dumps({"error": {"message": a.get("error", "EngineCore encountered an issue"), "type": "InternalServerError", "code": 500}}))
            await ev(raw_text="[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
            end("error sent")
            return False
        if how == "clean":  # the stream ends properly, but without a finish reason (a proxy that lost its server)
            writer.write(b"0\r\n\r\n")
            await writer.drain()
            end("ended without a finish reason")
            return False
        await ev({}, finish=fin)
        if a.get("with_usage", True):
            await ev(usage=u)
        await ev(raw_text="[DONE]")
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        end("finished", sent=sent)
        return False
    except (ConnectionError, OSError) as e:
        end("caller hung up", err=type(e).__name__)
        return False
    finally:
        w.cancel()


async def main():
    s = await asyncio.start_server(handle, "127.0.0.1", int(sys.argv[1]), limit=64 * 1024 * 1024)
    async with s:
        await s.serve_forever()


asyncio.run(main())
