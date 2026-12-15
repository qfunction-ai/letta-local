"""`import letta` must be thread-free and free of the otel SDK/exporter.

The sandboxed tool subprocess imports letta under the seccomp fork block
(block_fork: true, the landlock default). opentelemetry-sdk 1.46 gained a
class-body `Resource.create({})` in `opentelemetry/sdk/logs/__init__.py`
that runs resource detectors through a ThreadPoolExecutor at import time —
so a module-level chain into the otel SDK (letta/utils.py ->
letta/otel/tracing.py -> the OTLP exporter) killed every sandboxed tool
whose script takes `agent_state`. The fix keeps the SDK imports inside
`setup_tracing()` / `setup_metrics()`; this test pins the invariant from
the tool sandbox's side.
"""

import os
import subprocess
import sys

_PROBE = "\n".join(
    [
        "import sys, threading",
        "import letta",
        "threads = threading.active_count()",
        "prefixes = ('opentelemetry.sdk._logs', 'opentelemetry.sdk.logs', 'opentelemetry.exporter.otlp')",
        "loaded = sorted(m for m in sys.modules if m.startswith(prefixes))",
        "print('THREADS', threads)",
        "print('LOADED', loaded)",
    ]
)


def _run_probe(extra_env: dict) -> None:
    env = dict(os.environ)
    env.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert result.returncode == 0, f"the probe subprocess failed:\n{result.stderr}"
    # exactly the primordial thread: no resource-detector pool was started
    assert "THREADS 1" in result.stdout, f"threads were spawned at import:\n{result.stdout}\n{result.stderr}"
    # none of the otel SDK/exporter modules were loaded at import time
    assert "LOADED []" in result.stdout, f"otel SDK modules loaded at import:\n{result.stdout}\n{result.stderr}"


def test_import_letta_is_thread_free_under_the_sandbox_flag():
    # the sandboxed tool subprocess's exact condition: the wrapper sets
    # LETTA_SANDBOXED_TOOL_EXECUTION=1 before the script runs
    _run_probe({"LETTA_SANDBOXED_TOOL_EXECUTION": "1"})


def test_import_letta_is_thread_free_plain():
    # a plain `import letta` must be thread-free too — the invariant is
    # the import chain, not the flag
    _run_probe({})


def test_setup_tracing_still_installs_the_scrubbing_provider(monkeypatch):
    # the lazy imports must not break export: with an endpoint configured,
    # setup_tracing() installs a TracerProvider whose processor wraps the
    # scrubbing exporter exactly as before
    from letta.otel import tracing as tracing_module
    from letta.otel.tracing import QueryScrubbingSpanExporter

    captured = []
    monkeypatch.setattr(tracing_module, "is_pytest_environment", lambda: False)
    monkeypatch.setattr(tracing_module.trace, "set_tracer_provider", lambda provider: captured.append(provider))
    tracing_module._is_tracing_initialized = False
    try:
        tracing_module.setup_tracing(endpoint="http://127.0.0.1:4317", service_name="sandbox-fix-test")
    finally:
        tracing_module._is_tracing_initialized = False
    assert captured, "setup_tracing did not install a tracer provider"
    provider = captured[0]
    assert type(provider).__name__ == "TracerProvider"
    processors = provider._active_span_processor._span_processors
    assert len(processors) == 1
    exporter = processors[0]._batch_processor._exporter
    assert isinstance(exporter, QueryScrubbingSpanExporter)
