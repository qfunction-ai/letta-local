"""What a model server writes into an error stays with the operator of that server.

It can repeat the conversation, or name an address inside the network. The app reads what happened in
Theta's own words, and so does everybody who reads the records of the run and the step.
"""

import json
import logging
import time

import httpx
import openai
import pytest

from letta.errors import ContextWindowExceededError, LettaInvalidArgumentError, LLMError, in_our_own_words
from letta.services.error_words import the_sentence, where_it_happened
from tests.security import test_openai_surface_live as live

the_live_app = live.the_live_app
the_live_identity = live.the_live_identity
the_live_registry = live.the_live_registry
the_live_world = live.the_live_world
the_stub_model_server = live.the_stub_model_server
the_vllm_world = live.the_vllm_world

_WORDS = "secret-words at http://10.1.2.3:8000"
_A_WINDOW = f"This model's maximum context length is 4096 tokens. However, you requested 5000. {_WORDS}"

# what the model server does, and what is said about it
_THE_FAILURES = {
    **{str(a_status): f"The model server answered with the status {a_status}." for a_status in (400, 401, 403, 404, 422, 429, 500, 503)},
    "in the middle of the answer": "The model server answered with the status 500.",
    "a refused field": "The model server refused the field chat_template_kwargs.",
    "too long": "The conversation is too long for the model",
}


def _let_it_fail(the_failure):
    live._STATE.requests, live._STATE.answers = [], [{"text": "a word", "pieces": 9, "then": "fails", "the_words": _WORDS}] * 9
    the_text = {"a refused field": f"chat_template_kwargs is not supported: {_WORDS}", "too long": _A_WINDOW}.get(the_failure, _WORDS)
    if the_failure != "in the middle of the answer":
        live._STATE.a_raw_answer = live._a_failure(int(the_failure) if the_failure.isdigit() else 400, the_text)


def _send_it(the_world, the_agent, the_way):
    """The whole answer, as the caller sees it."""
    the_body = {"messages": [{"role": "user", "content": "hello"}]}
    if the_way.startswith("conversation"):
        the_body |= {"agent_id": the_agent, "streaming": the_way.endswith("stream")}
        return live._the_call(the_world, "POST", "/v1/conversations/default/messages", json=the_body).text
    if the_way == "async":
        the_answer = live._the_call(the_world, "POST", f"/v1/agents/{the_agent}/messages/async", json=the_body)
        the_end = time.monotonic() + 20
        while (the_run := live._the_call(the_world, "GET", f"/v1/runs/{the_answer.json()['id']}")).json()["status"] in (
            "created",
            "running",
        ):
            assert time.monotonic() < the_end
            time.sleep(0.1)
        return the_run.text
    return live._ask(the_world, the_agent, the_way, "hello")[1]


@pytest.mark.parametrize(
    "the_way, the_failure",
    [(a_way, a_failure) for a_way in ("native plain", "native stream") for a_failure in _THE_FAILURES]
    + [(a_way, a_failure) for a_way in ("conversation plain", "conversation stream", "async") for a_failure in ("500", "too long")],
)
def test_the_words_of_a_model_server_go_nowhere(the_vllm_world, caplog, the_way, the_failure):
    if (the_way, the_failure) == ("native plain", "in the middle of the answer"):
        pytest.skip("a whole answer has no middle")
    from letta.orm.step import Step

    the_agent = live._a_vllm_agent(the_vllm_world)
    _let_it_fail(the_failure)
    with caplog.at_level(logging.DEBUG):
        the_seen = _send_it(the_vllm_world, the_agent, the_way)
    live._STATE.a_raw_answer = None
    (the_run,) = live._the_run_row(the_agent)
    the_records = {
        "answer": the_seen,
        "run": json.dumps(the_run.metadata_),
        "run, as the app reads it": live._the_call(the_vllm_world, "GET", f"/v1/runs/{the_run.id}").text,
        "steps": json.dumps([a_row.error_data for a_row in live._the_rows(Step, Step.agent_id == the_agent)]),
        "log": "\n".join(logging.Formatter().format(a_record) for a_record in caplog.records if a_record.name.lower().startswith("letta")),
    }
    for a_place, a_text in the_records.items():
        assert "secret-words" not in a_text and "10.1.2.3" not in a_text, (a_place, a_text[-900:])
    assert the_run.status == "failed"
    for a_place in ("answer", "run", "steps"):
        assert _THE_FAILURES[the_failure] in the_records[a_place], (a_place, the_records[a_place][-900:])
    if the_failure == "too long":
        assert "4096 tokens" in the_seen


def _an_answer(the_status):
    return httpx.Response(the_status, request=httpx.Request("POST", _WORDS.split()[-1]))


def _made_from(an_error, another):
    """`another`, raised while `an_error` was handled, as the clients do."""
    try:
        try:
            raise an_error
        except Exception:
            raise another
    except Exception as e:
        return e


@pytest.mark.parametrize(
    "an_error, the_words",
    [
        (LettaInvalidArgumentError("Leave that out."), "INVALID_ARGUMENT: Leave that out."),
        (in_our_own_words(LLMError("It took too long.")), "It took too long."),
        (LLMError(_WORDS), "The request to the model failed."),
        (ContextWindowExceededError(_WORDS), "The conversation is too long for the model."),
        (openai.RateLimitError(_WORDS, response=_an_answer(429), body=None), "The model server answered with the status 429."),
        (
            _made_from(openai.NotFoundError(_WORDS, response=_an_answer(404), body=None), LLMError(_WORDS)),
            "The model server answered with the status 404.",
        ),
        (httpx.ReadError(_WORDS), "The request to the model failed."),
        (KeyError(_WORDS), "The server had an error: KeyError."),
    ],
    ids=lambda a_value: a_value if isinstance(a_value, str) else type(a_value).__name__,
)
def test_what_is_said(an_error, the_words):
    assert the_sentence(an_error) == the_words
    assert "secret-words" not in where_it_happened(an_error)
