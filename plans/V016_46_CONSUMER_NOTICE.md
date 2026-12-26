# v0.16.46 consumer notice

**From:** the Theta maintainers
**Date:** 2026-12-24

## What changes for consumers

### A tool call the model did not finish never becomes a tool call

Until now, a tool call whose arguments did not parse could be
**repaired**: the server cut the last characters off and added a quote
and braces until the text parsed. A call like `{"host": "10.20.30.4`
became `{"host": "10.20.30"}` - and the tool ran with an address the
model never wrote, or a person approved it.

**From this release, arguments that the model did not finish are never
run, never shown to a person, never sent to the caller as a call, and
never repaired.** The turn ends with the stop reason
`max_tokens_exceeded` instead. On the native API the turn ends with a
**200** and the stop reason `max_tokens_exceeded`, and the run is
`failed`. On the OpenAI endpoint a turn that ended with a cut-off
**call** is an **error**. A cut-off **text** comes back with **200**
and `finish_reason: "length"` there (see below).

Nothing of the call is stored: only your message, and the thinking and
the text that came before the call. The next message in the same
conversation gets a normal answer.

If the model stopped for another reason than the limit, for example
`abort` or `content_filter`, the turn ends with `llm_api_error`.

This is the change to check before you upgrade: a model that used to
have its cut-off call run with a repaired value will now have the turn
end instead.

**A call that ends exactly at the limit is refused too.** A call that
is complete but lands on the limit is treated as cut off. The limit is
the agent's `max_tokens`; give the agent a higher one if its answers
are long.

**If you run vLLM, do not set `max_new_tokens` in its generation
config.** Our server cannot see that limit, and a call that is cut
there can still look complete to us.

### A call whose arguments cannot be read is told to the model, not guessed

When the arguments of a call are unreadable but the answer was not cut
off, the model is told, **at most twice in a turn**, with a fixed pair
that holds **nothing of what the model wrote** - not even in part. If
the model does not send the whole call again, the turn ends with the
stop reason `invalid_tool_call`.

**The caller receives nothing of the call**, and the security event
`tool_denied` holds the reason, the tool's name when the agent has
that tool, and no arguments.

What can't be read: anything that isn't one whole JSON object, `null`,
a key that occurs twice, `NaN` and `Infinity`, and no text at all for
a tool that has parameters. If an answer has several calls, those that
can be read run.

**Older agent types** (`memgpt_v2_agent` and before) follow the same
rules, but have no second try: the turn ends with `invalid_tool_call`.
When they stream word by word, the pieces of a call arrive before its
end is known. Act on a call only when the turn has ended well.

If one call of an answer waits for approval, or for your own code, the
model isn't told about another call of the same answer that couldn't
be read. It never ran, and the event `tool_denied` shows it.

**A call that waited for approval since before the update** and can't
be read is refused, whatever the person answers.

**Two settings have no effect any more:** `tool_call_retry_count` and
`json_repair_level` in the model constraints.

**Arguments with backslashes** (`C:\new`, `\d+`) now reach a tool
unchanged with Gemini, without streaming too.

**An empty pair of arguments is still a call** when the model sends
it: a tool that has no parameters of its own runs, and a tool whose
required argument a tool rule fills in runs. That is unchanged.

### The model says why it stopped, and the server passes it on

Every provider says why it stopped, in its own words. The server now
reads that reason from every provider - OpenAI, Anthropic, Gemini and
vLLM - and passes it on in one set of names: `stop` for a complete
answer, `length` for an answer that was cut at the limit, and
`tool_calls` for an answer that ended in a call. The other ways to
stop early keep the provider's own word.

**On the OpenAI endpoint, an answer that was cut at the limit comes
back with a 200 and `finish_reason: "length"`** - as OpenAI's own API
does - instead of an error. On the native API the turn ends with the
stop reason `max_tokens_exceeded` and the run is `failed`. A turn that
ran out of the **run's own** token budget is a different thing, and
stays an error.

**An answer with only thinking, cut at the limit**, comes back with an
empty text and the same `length`, instead of failing with an empty
response.

### One word for a call

A call is `tool_calls` now, everywhere - the whole-answer path and
the streaming path alike. Nothing in the server's own code reads the
old word, and the OpenAI endpoint's `finish_reason` is the one a
client of that API expects.

### A thinking level for vLLM

There is a new, optional setting: `thinking_level` in the `model_settings`
of a vLLM agent, with `low`, `medium` or `high`. It's empty by default, and
then no level is sent. `null` takes a level back.

`reasoning.reasoning_effort` stays what it was for vLLM, a switch: `none`
is off, everything else is on. It is never sent as a level, because many
agents have `high` there although nobody chose it. When the switch is off,
no level is sent.

**If the model server refuses the switch or the level,** the turn no longer
fails. The request is sent again without the refused field, and the server
isn't asked again for ten minutes.

**The operator can say it beforehand,** with three lists of model names with
commas, as vLLM lists its models. An agent's settings can't overrule them:

- `VLLM_MODELS_WITHOUT_THINKING_SWITCH`: never gets `chat_template_kwargs`
- `VLLM_MODELS_WITHOUT_THINKING_LEVEL`: never gets a level
- `VLLM_MODELS_THAT_ALWAYS_THINK`: can't stop thinking, such as gpt-oss.
  Off is sent as the level `low`

The start log has a line for each name, and says so if the model server
lists no model with that name.

### One failed check no longer turns native tool calls off

Before the first turn with a model, Theta asks the model server whether the
model makes native tool calls. If not, the tools go into the prompt.

Until now, one failed check decided this until Theta was restarted, for
example when the model server was still loading. Of many turns that began at
the same time with a new model, only the first got native calls.

- **A check that couldn't tell decides nothing.** The turn works with the
  tools in the prompt, and the next check comes after a minute, or after five
  if the model server refused the key.
- **A clear answer is checked again after ten minutes,** in the background.
  No turn waits for that. So a model server that got another configuration is
  noticed without a restart.
- **Turns that begin together wait for the same check,** at most 30 seconds.
- **A no needs two complete answers without a call,** or the server's own words
  that it doesn't support tools.

The check uses the same TLS settings as every other request now. A private
certificate authority belongs in `SSL_CERT_FILE`; `REQUESTS_CA_BUNDLE` no
longer counts here. The result of a check, or the reason why it couldn't tell,
is in the log.

## A time limit for a request to the model

A request to a local model server now ends after **600 seconds**, counted from
sending it to the last piece of the answer. Until now, a server that sent
something now and then could hold a turn until the run's own limit, and a
request that timed out was sent again while the model still worked on the first.

- **For the operator:** `LETTA_LOCAL_LLM_REQUEST_TIMEOUT_SECONDS` (1 to 1800),
  or `local_llm: request_timeout_seconds` in `conf.yaml`.
- **For an app:** the optional field `llm_timeout_seconds` in a message, on
  every way in: the agent's and the conversation's messages and the OpenAI
  endpoint. It counts for each request to the model in that turn. A value above
  the operator's limit is lowered to it; zero, a negative number or a text is
  refused (422, and 400 on the OpenAI endpoint).
- **What the caller sees:** the error `llm_timeout`, and the connection to the
  model server is closed. If the run's own limit comes first, the run ends with
  `max_wall_clock_exceeded`, now also in the middle of a request.
- **What is sent again,** at most twice and within the same limit: a connection
  that could not be opened, and the answers 429, 502 and 503. A timeout, a
  broken connection, a 500 and a 504 are not sent again, because the model may
  have worked on the request already. An app that repeats a turn after such an
  error should know that tools may have run in it.

Cloud providers keep their own limits, also those that speak OpenAI's language,
such as Mistral and Cerebras.

## One turn at a time, on every way in

Two turns of the same conversation at the same time stored their messages over
each other. Most ways in refused a second message with a 409 already. **Now all
of them do.** New are these:

- `POST /v1/agents/{id}/messages`, with and without streaming, and its
  `/stream` and `/async`,
- `POST /v1/conversations/{id}/messages` with `streaming: false`.

An agent's own messages and its conversation `default` are the same
conversation. Two different conversations of one agent don't block each other.
Batches (`/v1/messages/batches`) still take no lock.

**What an app does with the 409:** wait until the run ends and send the message
again, or cancel the run first; after a cancel, the next message works at once.
The refused message isn't stored. An agent that waits for the result of a tool
that the app runs, or for an answer to an approval, isn't busy. If the app sends
one before the stream with the call has ended, it waits for that end, for three
seconds at most. If the same answer comes twice at the same time, the second one
gets the 409.

**A message that came right after a turn could make the model forget that turn.**
It got the list of messages from before it. The history showed the turn, but the
model didn't see it any more. Now each turn reads that list when it has the
conversation for itself.

**Both 409s have a code now:** `error_code` is `CONVERSATION_BUSY` or
`PENDING_APPROVAL`, at the top of the body. All fields from before are still
there. With Redis, `CONVERSATION_BUSY` also names the `run_id`. If a stream has
begun already, the error event in it has the same `error_code`.

A plain message to a conversation now has a run that knows its conversation and
ends as `completed` or `failed`. Before, it stayed `created`, and a cancel of
the conversation didn't find it.

**An agent that sends a message to a busy agent** gets the same refusal as the
result of its tool.

## A stop reaches the model server

Until now, a stopped run went on waiting for its answer, and the model went on
writing it. Now the request to the model ends as well, with every way to stop a
run: `/v1/agents/{id}/messages/cancel`, `/v1/conversations/{id}/cancel` and
`/v1/runs/{id}/abort`. It takes effect at once in the worker that has the run,
and after about a second in another one. The same happens when the run is deleted
or its app is revoked.

- The next message to the conversation works at once, also after an abort.
- Nothing of the stopped answer is stored. The run says `cancelled`, as before.
- A stop also ends the check of a model and a summary, and no other try begins.
- There is a new security event, `run_cancelled`: the run, the agent and who
  asked. A second stop of the same run writes none.
- **A caller who only closes the connection stops nothing, as before.** The turn
  ends and is stored. The one exception is a stream on the OpenAI endpoint: there
  the turn ends, and now the request to the model does too. To stop a run,
  cancel it.

This covers OpenAI-compatible model servers such as vLLM and Ollama's `/v1`.

## A conversation is locked as long as its run

While a run goes on, a second message to the same conversation gets a 409. The
lock used to live for the run's limit plus a minute. A tool that took longer let
a second turn in, and after a crash the conversation was blocked for 16 minutes.
Now the lock lives for **three minutes** and is renewed while the run goes on.

- After a crash, the conversation is free again after three minutes at most.
- If Redis doesn't answer for a while, the run goes on.
- A run that finds its lock with another run ends as `failed`, before its next
  step or tool. The error says so, with the `error_code` `CONVERSATION_LOCK_LOST`.
- **A caller that stops reading a stream** doesn't keep the conversation for ever:
  the request to the model ends at its time limit, and the lock isn't renewed any
  more five minutes after the run's own limit. Such a run stores nothing any more.
  With the run's limit switched off (0), it does keep the conversation until it
  leaves or the run is stopped.

**A summary that takes longer than the time limit is asked for once.** Until now
it was tried up to three more times in other ways, each of them against the same
slow server.

## A model on vLLM keeps its thinking until the turn ends

A model that thinks before it calls a tool now gets that thinking back with
the tool's result. Until now it was lost exactly there, so the model had to
think it all again after each call.

- **A turn goes from your message to the model's answer.** A tool that your own
  code runs, or an approval, continues the turn. Your next message begins a new
  one, and the thinking of earlier turns isn't sent.
- **Only the model that thought it gets it:** the same name at the same address.
  Thinking from an agent file is never sent.
- **It makes prompts longer.** If the window gets tight, the oldest thinking
  goes first, before a summary is made. A summary never holds any.
- The operator can switch it off for a model, with its name in
  `VLLM_MODELS_WITHOUT_KEPT_THINKING`.

For other providers nothing changes, with one exception: a provider of the
OpenAI kind no longer gets what another model thought.

**A message can't hold the model's thinking.** On the native API, a content
part of the type `reasoning`, `redacted_reasoning`, `omitted_reasoning` or
`summarized_reasoning` in a message to an agent, or in the first messages of a
new agent, is refused with a **400**. If your app sends the content of earlier
answers back, leave those parts out. The OpenAI endpoint drops them, as before.

## Answers word by word from vLLM

An app that asks for words now gets them from a model on vLLM too, while the
model writes: with `stream_tokens: true` on the native API, and with
`stream: true` on the OpenAI endpoint. Until now it got the whole message at
the end. Everybody else gets whole answers, as before.

- **Only for agents of the type `letta_v1_agent`.** The older types keep getting
  whole messages.
- **A short answer still comes in one piece.** The server holds back the newest
  200 characters or so, to keep a secret marker of the system prompt out of the
  answer. That holds for the text, not for the thinking.
- **The text before a call comes before the call.** A person reads why the agent
  asks before the request for approval arrives. The arguments of a call come
  when the call has passed its checks, not in pieces while the model writes.
- **If the answer breaks off, is stopped or takes too long,** the caller keeps
  what it has read. What was held back is dropped, then the error comes, and
  nothing of that answer is stored.
- What is stored, the status of the run and the stop reason are the same with
  and without words. One exception: an agent with prompt-mode tool calls whose
  first answer has only thinking and no text. With words the run is `completed`
  and the answer is empty, without words it is `failed`.
- The operator can switch it off with `VLLM_WORD_STREAMING=false`.

For every provider: the end of a text that was held back now has the same `id`
as the text before it, and comes before the next call. Until now it came at the
end of the whole turn, under an `id` of its own.

With agents of the type `letta_v1_agent`, an error in the middle of an answer now
has the same `error_type` as one before its first word, for every provider:
`llm_timeout`, `llm_rate_limit`, `llm_authentication` or `llm_error`. Until now it
was always `internal_error`, after a second `stop_reason`.

The end of an answer doesn't wait for a summary any more that is made after it.

## An error says what happened, in Theta's own words

Until now, the native API passed on what a model server or a provider wrote into
its error: in `detail` of the answer and of the error event, in the run's
`metadata.error`, and in `error_data` of the step. That text can repeat the
conversation or name an address inside your network. **Now `detail` is one of a
few sentences,** as the OpenAI endpoint has kept that text back already:

- The model server answered with the status 500. *(or another one)*
- The conversation is too long for the model, which takes 32768 tokens.
- The model server refused the field chat_template_kwargs.
- The request to the model took longer than 600 seconds and was closed.
- The model server couldn't be reached, or the connection broke.
- The model's answer was empty.
- The request to the model failed.

The status codes, `type`, `error_type`, `error_code` and `message` stay as they
are, and so do the texts of Theta's own errors. **If your app reads the text of
`detail`,** use `type` or `error_type` instead. For the full text of an error,
look into the log of the model server.

## What is stored is what the caller read

When an answer came word by word, the end of a longer answer (about 200
characters) was stored in the wrong place. The caller read the right text, but
the conversation kept the wrong one, and the model saw it in the next turn. It
happened with models of the type `openai` and other providers that send words;
models on vLLM and Ollama weren't affected. Texts that are stored already stay
as they are. The filter for the canary now also covers what is stored.

## Uploaded files

`markitdown` 0.1.10 reads PDFs now, and each file in a process of its own. That
process gets none of the server's passwords and keys. It isn't a sandbox: it runs as
the same user as the server. It has limits:

- `LETTA_FILE_PARSER_MEMORY_MB`, 2048 by default (on Linux),
- `LETTA_FILE_PARSER_SECONDS`, 300 by default,
- ten million letters of text, which is more than a very long book.

A file that needs more is refused, and the server goes on. Until now, a PDF of a
few kilobytes could fill the memory of the whole server. Two files are read at the
same time; others wait. A long PDF takes several times as long as before: 700 pages
took between one and one and a half minutes in our test, and 215 MB.

## The same id for two calls

Some model servers count the calls of each answer from zero, so a later call can
have the id of an earlier one. Then the later one gets an id of its own now, in the
stream and in what is stored. An answer to the old call can't count for the new one,
as long as the old one is still in the conversation that the model sees. After a
summary it isn't, so don't let a person answer a request twice.

## The list of steps

`GET /v1/steps/` answered every request with a 400, also in earlier releases. It works
now, newest step first, and `order=asc` gives the oldest first.

## Security events are deleted after a year

Until now nothing ever deleted them. From this version on, events older than 365 days go
(`LETTA_TELEMETRY_SECURITY_EVENT_RETENTION_DAYS`, from 90 to 3650). If you must keep them
longer, set it before you update. Each deletion is an event itself, `security_event_retention`,
with the number and the date. It goes slowly: at most ten days of events for each day that
the server runs, so that a wrong clock can't empty the log.

## A server on SQLite no longer locks itself

If a caller left, or a run was stopped, at the moment of a write, the database could stay
locked: after that, every request that writes failed with a 500 until the server started again.
This was rare, and it concerned SQLite only. The cause was in a library, and its new version is in.

## A model server that moves

A new address in `VLLM_API_BASE` (or in the setting of another server of your own) counts from
the next start, also for agents that exist already. In earlier releases the database kept
the address of the first start, and every request of every agent was refused.

Embedding models are different: agents, folders and archives keep their own copy of the
address. The log of the start lists those with an old one and says how to repair them
(`endpoint report: …`). In earlier releases one agent without an embedding model was
enough to end that report without a list.

## The known limits

The limits of 0.16.45 are in
[plans/V016_45_CONSUMER_NOTICE.md](V016_45_CONSUMER_NOTICE.md), and
they still hold. The two that this release changes:

- **A cut-off answer ends the turn**, and the run is `failed`. It is
  not an error the caller has to interpret: the stop reason says
  `max_tokens_exceeded`.
- **A tool that the caller runs ends the run**, and its result comes
  back in a new run. If the call was cut off, it is never handed
  over, and the conversation is free for the next turn.

## Before you upgrade

**With Docker Compose, copy the agents' files out before you update**
(see "The compose stack keeps the agents' files" in the 0.16.45 notice).
Update in the folder you already have: Compose names containers and
volumes after the project, and new names start empty.

**Answer or cancel open approvals before the upgrade.** An approval
from 0.16.45 whose arguments cannot be read is refused when the yes
arrives: the tool does not run, a fixed text says so, and the
conversation is free. A no works as always.
