"""The vLLM isolation checker's probe credentials travel through the
exec environment, never argv: a credential in argv is visible to every
process listing on the container. The helpers read the value once into
the header and remove it."""

import pathlib

SCRIPT = "scripts/vllm-reference/check_vllm_isolation.sh"


def _source():
    return pathlib.Path(SCRIPT).read_text()


def test_no_key_argument_reaches_a_python_invocation():
    source = _source()
    assert 'python3 - "$PROXY_KEY"' not in source, "the key must not travel as a python argument"
    for line in source.splitlines():
        if "python3 -" in line:
            args = line.split("python3 -", 1)[1]
            assert '"${3:-}"' not in args, f"the auth header value must not travel as a python argument: {line}"
            assert "$PROXY_KEY" not in args, f"the key must not travel as a python argument: {line}"


def test_the_probe_key_travels_through_the_exec_environment():
    source = _source()
    # the value rides the docker client's environment (the shell prefix is
    # not part of any process's argv); -e carries only the NAME, which
    # compose resolves from the client environment
    assert source.count('VLLM_PROBE_KEY="$PROXY_KEY" $COMPOSE exec -T -e VLLM_PROBE_KEY ') == 4, (
        "each probe block uses the name-only -e with the value in the client environment"
    )
    assert source.count('os.environ.pop("VLLM_PROBE_KEY", "")') == 4, (
        "each probe body reads the key once from the environment and removes it"
    )


def test_the_auth_header_value_travels_through_the_exec_environment():
    source = _source()
    assert 'VLLM_PROBE_AUTH="${3:-}" $COMPOSE exec -T -e VLLM_PROBE_AUTH ' in source, (
        "http_status uses the name-only -e with the value in the client environment"
    )
    assert 'os.environ.pop("VLLM_PROBE_AUTH", "")' in source, "http_status reads it once and removes it"


def test_no_value_form_of_e_remains_anywhere():
    source = _source()
    assert "-e VLLM_PROBE_KEY=" not in source, "the =value form puts the value on the host command line"
    assert "-e VLLM_PROBE_AUTH=" not in source, "the =value form puts the value on the host command line"


def test_the_remaining_argv_uses_are_positions_not_credentials():
    source = _source()
    # whatever argv use survives must not carry the key or an auth header
    for line in source.splitlines():
        if "sys.argv" in line or "python3 - \"$" in line:
            assert "PROXY_KEY" not in line, f"a key still travels via argv: {line}"
            assert "PROXY" not in line.split("#")[0].replace("VLLM_PROBE_KEY", "").replace("VLLM_PROBE_AUTH", ""), (
                f"a proxy credential still travels via argv: {line}"
            )
