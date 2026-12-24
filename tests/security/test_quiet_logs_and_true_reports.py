"""What a failed connection writes to the log, and what the server says about itself."""

import asyncio
import logging

import pytest


@pytest.mark.parametrize("the_type", ["sse", "streamable_http"])
def test_a_failed_mcp_connection_logs_no_secret(the_type, monkeypatch, caplog):
    from letta.errors import LettaMCPConnectionError
    from letta.functions.mcp_client.types import SSEServerConfig, StreamableHTTPServerConfig
    from letta.services.mcp import fastmcp_client

    the_address = "https://mcp.example.com/mcp?token=planted-in-the-address"

    class _AClientThatFails:
        def __init__(self, *_, **__):
            pass

        async def _connect(self):
            raise RuntimeError(f"no answer from {the_address}")

    monkeypatch.setattr(fastmcp_client, "Client", _AClientThatFails)
    the_settings = {"auth_header": "Authorization", "auth_token": "planted-token", "custom_headers": {"X-Api-Key": "planted-header"}}
    if the_type == "sse":
        the_client = fastmcp_client.AsyncFastMCPSSEClient(SSEServerConfig(server_name="the server", server_url=the_address, **the_settings))
    else:
        the_config = StreamableHTTPServerConfig(server_name="the server", server_url=the_address, **the_settings)
        the_client = fastmcp_client.AsyncFastMCPStreamableHTTPClient(the_config)

    # the server's own loggers may not reach the root logger in a test
    the_lines = []
    monkeypatch.setattr(fastmcp_client.logger, "warning", lambda a_text, *_, **__: the_lines.append(a_text))
    with pytest.raises(LettaMCPConnectionError) as the_error:
        asyncio.run(the_client.connect_to_server())
    (the_line,) = the_lines
    assert "the server" in the_line and "RuntimeError" in the_line
    assert "planted" not in the_line and "planted" not in str(the_error.value)
    assert "https://mcp.example.com/mcp" in str(the_error.value)


def test_no_log_line_about_mcp_holds_a_configuration_an_address_or_headers():
    """An error's text can hold the address, so these lines name the kind of error only."""
    import ast
    from pathlib import Path

    import letta

    the_root = Path(letta.__file__).parent
    the_files = [*(the_root / "services" / "mcp").glob("*client.py"), the_root / "services/mcp_manager.py", the_root / "services/mcp_server_manager.py"]
    the_routes = [the_root / "server/rest_api/routers/v1" / a_name for a_name in ("tools.py", "mcp_servers.py")]
    the_faults = []
    for a_file in the_files + the_routes:
        for a_node in ast.walk(ast.parse(a_file.read_text())):
            if not (isinstance(a_node, ast.Call) and ast.unparse(a_node.func).startswith(("logger.", "log."))):
                continue
            for a_part in ast.walk(a_node):
                if isinstance(a_part, ast.FormattedValue):
                    a_value = ast.unparse(a_part.value)
                    is_whole_error = a_value in ("e", "str(e)", "exc", "str(exc)") and a_file not in the_routes
                    if is_whole_error or a_value in ("request", "mcp_config") or any(a_word in a_value for a_word in ("headers", "server_url", "model_dump")):
                        the_faults.append(f"{a_file.name}:{a_node.lineno} {a_value}")
    assert not the_faults


def test_what_an_address_keeps():
    from letta.services.mcp.base_client import without_queries

    for a_text, the_result in {
        "no answer from https://a.example/mcp?token=x&y=(1), sorry": "no answer from https://a.example/mcp sorry",
        "'https://user:word@a.example:8000/mcp#part' failed": "'https://a.example:8000/mcp' failed",
        "https://a.example?token=x": "https://a.example",
        "what is 1 / 2?": "what is 1 / 2?",
    }.items():
        assert without_queries(a_text) == the_result


def test_a_long_error_does_not_hold_the_server_up():
    import time

    from letta.services.mcp.base_client import without_queries

    the_start = time.monotonic()
    for a_piece in ("a", "://", "://a?", "a@", "://@"):
        without_queries(a_piece * 100_000)
    assert time.monotonic() - the_start < 5


@pytest.mark.parametrize("a_name", ["httpx", "httpx2"])
def test_requests_to_other_servers_are_not_logged_one_by_one(a_name):
    import letta.log  # noqa: F401  it sets the levels

    assert logging.getLogger(a_name).getEffectiveLevel() >= logging.WARNING


def test_the_server_says_when_it_is_open(monkeypatch):
    from letta.security import server_credentials
    from letta.server.rest_api.routers.v1.health import check_health

    # a password is there in both cases: the server makes one if there is none
    monkeypatch.setattr(server_credentials, "_server_password", "a-password")
    for a_setting, is_secure in (("true", True), ("false", False)):
        monkeypatch.setenv("LETTA_SERVER_SECURE", a_setting)
        assert asyncio.run(check_health()).secure_mode is is_secure


@pytest.mark.parametrize("a_setting", [{"window": 8, "threshold": 4}, {}])
def test_a_loop_setting_without_enabled_is_on(a_setting, monkeypatch):
    from letta.security.policy import ToolCallPolicy
    from letta.settings import settings

    monkeypatch.setattr(settings, "default_loop_detection", a_setting)
    assert ToolCallPolicy.with_deployment_default_loop_detection(None).loop_detection.enabled is True


def test_a_settings_file_with_an_error_is_named(tmp_path, monkeypatch, capsys):
    from letta.config_file import load_config_file

    the_file = tmp_path / "conf.yaml"
    the_file.write_text("letta:\n  a: [1,\n")
    load_config_file(the_file)
    assert str(the_file) in capsys.readouterr().err


def test_an_approved_call_is_not_asked_for_again_when_its_type_is_wrong():
    from letta.security.policy import PolicyAction, PolicyChecker, PolicyCondition, PolicyOperator, PolicyRule, ToolCallPolicy

    the_condition = PolicyCondition(field="tool_args.amount", operator=PolicyOperator("gt"), value=100)
    the_question = PolicyRule(name="ask", condition=the_condition, action=PolicyAction.REQUIRE_APPROVAL, priority=20)
    the_refusal = PolicyRule(name="never", condition=the_condition, action=PolicyAction.DENY, priority=10)
    the_context = {"tool_args": {"amount": "much"}}

    the_checker = PolicyChecker(policy=ToolCallPolicy(rules=[the_question]))
    assert the_checker.check("pay", eval_context=dict(the_context)).action == "require_approval"
    assert the_checker.check("pay", eval_context=dict(the_context), waive_approval=True).action == "allow"
    # a deny rule still counts after the approval
    the_checker = PolicyChecker(policy=ToolCallPolicy(rules=[the_question, the_refusal]))
    assert the_checker.check("pay", eval_context=dict(the_context), waive_approval=True).action == "deny"


def test_a_duplicate_is_refused_without_the_statement():
    from sqlalchemy.exc import IntegrityError

    from letta.orm.errors import UniqueConstraintViolationError
    from letta.orm.provider import Provider

    the_error = IntegrityError("INSERT INTO providers (planted)", {"a": "planted"}, Exception("UNIQUE constraint failed: providers.name"))
    with pytest.raises(UniqueConstraintViolationError) as the_refusal:
        Provider._handle_dbapi_error(the_error)
    assert "planted" not in str(the_refusal.value)
