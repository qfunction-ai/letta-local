# v0.16.45 consumer notice

**From:** the Theta maintainers
**Date:** 2026-12-24

## The product is now called Theta

This release renames the product. It was called Letta Local until
version 0.16.44.

- **The new name:** Theta.
- **The new image address:** `ghcr.io/qfunction-ai/theta`. The old
  address, `ghcr.io/qfunction-ai/letta-local`, gets **no new
  versions** (its `latest` tag stays at the last old release, so it
  gets no security fixes); the versions already published there stay
  where they are.
- **The new command:** `theta`, next to `letta`. Both start the same
  program, and `letta` keeps working, so nothing that calls `letta`
  has to change. After an update of a source install, run
  `pip install -e '.[postgres,server]'` again to get the new command.
- **Checking the signature of an older image:** images up to 0.16.44
  are at the old address and were signed under the old repository name.
  For those, use `letta-local` in place of `theta` in both the
  certificate identity and the image address.
- **The server names itself `Theta` to other servers.** The
  `User-Agent` of its web requests changes from `Letta/…` to
  `Theta/…`, and from `LettaBot/1.0` to `ThetaBot/1.0`. If a server
  of yours lets the old value through by name, add the new one.
- **Two files are gone:** `PRIVACY.md` and `TERMS.md` were the Letta
  project's texts about its hosted service. They never applied to this
  server. The licence and the credits stay.

**For the new name, an installation needs one change: the address of
the image.** Use `ghcr.io/qfunction-ai/theta:0.16.45` in place of
`ghcr.io/qfunction-ai/letta-local:0.16.44`. This release has other
changes that need action, so read the sections below first.

**With Docker Compose, copy the agents' files out before you update**
(see "The compose stack keeps the agents' files" below). Update in the
folder you already have: Compose names containers and volumes after the
folder, and the database is in its `.persist/pgdata`. A new clone in
another folder starts empty.

**With `docker run`,** stop and remove the old container first, and
mount the volumes you already have, under their own names.

These names stay:

- every `LETTA_…` setting, and the volume `/data/letta`;
- the database, its user and its volumes, and the service names in
  `compose.yaml`;
- the Python package `letta` and every import of it;
- the `letta` command;
- `LICENSE`, and the credits to the Letta project in `NOTICE` — the
  licence requires them.

The notices of the older releases keep their old name: they describe
what those releases were called at the time.

## What changes for consumers

### Python floor for installs from source

Installing from source now requires Python 3.11.5 or later: the
dependency lock carries versions that no longer support older 3.11
patch releases. The published image is unaffected.

### The desktop and external-tools extras move to LangChain 1.x

The optional `external-tools` and `desktop` extras now install LangChain
1.x, so LangChain-based tool code written against the 0.3 interfaces may
need updating. The published image does not include these extras.

### The image no longer ships npm, npx or corepack

The published image keeps node but removes its package managers — npm,
npx and corepack — because their bundled dependency trees cannot take the
published vulnerability fixes. Stdio MCP servers configured with `npx`
will not start in this image (stdio MCP itself remains off by default).
`uvx` and servers launched with an absolute command still work. Anyone
who needs npm-launched tools can build a derived image on top of this
one and add them back. Creating a stdio MCP server whose command cannot
start now answers 400 and stores nothing.

### Postgres versions

External Postgres is tested with 17 in CI; the single-container image
bundles 17; the shipped compose file currently runs the older pinned
image `ankane/pgvector:v0.5.1` (Postgres 15) — that changes when the
compose default is hardened.

### The image ships no default database password

The image no longer carries a default database password in its
environment. Single-container installs generate one on first boot and
keep it on the volume, exactly as before. Anyone who relied on the old
default must pass their own database password.

### The image's account tools and bundled collector are current

The base image's account tools and the bundled OpenTelemetry Collector
are updated to current fixed releases; the collector is now 0.167.0.
In 0.16.44 the ClickHouse and SigNoz telemetry export modes did not
start; they work again in this release.

### The Anthropic SDK and the model providers served through it

The Anthropic SDK upgrade carries the provider's 2026-10-21 API version, which removed the `temperature`, `top_p` and `top_k` settings: an agent's temperature no longer applies to Anthropic models (requests use the provider's default), and the API key now travels as `Authorization: Bearer` instead of `X-Api-Key`. The temperature setting still applies to MiniMax models served through the Anthropic client — checked only against a local recorder, not against MiniMax's live API; those requests also change to `Authorization: Bearer`.

The Mistral SDK upgrade moves the file OCR parser to the new client (the OCR interface itself is unchanged) and puts its request on the same guarded transport as the other providers.

### Network-enabled tools

Network-enabled tools may open only plain TCP sockets; other socket types are refused.

### Sandboxed tools on x86_64 hosts

On x86_64 hosts, 0.16.44 refused sandboxed tools because Landlock wasn't detected. If you set LETTA_ALLOW_UNSANDBOXED=true as a workaround, remove that setting after upgrading.

### API changes: the wall-clock stop reason

A run stopped by the wall-clock budget (default 900 seconds) now reports the stop reason `max_wall_clock_exceeded` instead of `max_tokens_exceeded`; the run status stays failed. Strict clients must accept unknown stop reasons (treat any unrecognized value as a failed run).

### Tool output capture limit

Each tool's captured stdout and stderr stream is capped at 1 MiB by default (operator setting `tool_output_max_stream_bytes`); a tool exceeding the cap is terminated with a clear error instead of buffering without bound.

### Tool resource limits

Sandboxed tools run under resource limits set before exec: no core dumps (`RLIMIT_CORE` 0), 256 open file descriptors, a 64 MiB per-file write cap, and a CPU-time ceiling (the tool timeout plus a grace margin). Each is an operator setting; the address-space limit stays unset unless opted in.

### The context-ratio stop and compaction

This replaces the 0.16.44 known limit on the context ratio. On the default agent loop (v3), runs now compact at the 90% trigger instead of stopping at 70%: the context-ratio stop fires only when compaction cannot bring the context under the limit, or immediately when an app explicitly set a lower `token_budget_context_ratio` (the value stays capped at 0.7). The v1 and v2 loops keep the 70% cap (they have no compaction).

The explicit limit is a hard stop: the run ends with `max_tokens_exceeded` after the step that crosses it, and it is not compacted first. While a conversation is over that limit, its turns keep ending this way: compact it (`POST /v1/conversations/{conversation_id}/compact`), raise the limit or remove it. A value of 0.7 or higher is the same as no value, and so is one that is not a usable number (text, zero, a negative number): the default applies.

### The operator's run budget is the ceiling, also above 500,000

In 0.16.44 every run was cut to 500,000 tokens, even when the operator had set `LETTA_DEFAULT_TOKEN_BUDGET_RUN` higher. Now the setting works. **If your setting is above 500,000, every agent without a lower value of its own may now use up to your setting in one run.** Lower the setting if you don't want that. With the default setting nothing changes. An agent's own `token_budget_run` can still only lower the limit.

The admin's budget increase (`PUT` and `DELETE /v1/agents/{agent_id}/run_budget_increase`) now works for an agent in any organization, and its security event belongs to the organization that owns the agent. Before, it answered 404 for every agent outside the admin's own organization. The increase still has an effect only when the operator sets `LETTA_ALLOW_AGENT_BUDGET_INCREASE=true`.

### Reasoning can be changed after an agent is created

- `PATCH /v1/agents/{agent_id}` with `reasoning: true` or `false` now changes the agent. Before, it answered 200 and changed nothing. It still has no effect on a cloud model whose reasoning can't be turned off.
- For a vLLM model, `model_settings: {"provider_type": "vllm", "reasoning": {"reasoning_effort": "none"}}` now turns the model's thinking off, and every other value turns it on. vLLM has no levels between the two. If you leave `reasoning` out, nothing changes.
- An agent on vLLM now reads back the value that is in use. Before, it always read back `none`, so writing the settings back unchanged could look like a request to turn thinking off.
- **Check conversations on vLLM that have their own `model_settings` with `none`:** they ignored it until now, and they run without thinking from this release on. Set the value again if you want it on.

### A background run ends even when Redis fails

When Redis goes away during a background run, the run is recorded as `failed`. Before, it stayed `running`. The server then tries for about half a minute to finish the stream and to free the conversation. If Redis is away for longer, the conversation is free when the lock expires, about sixteen minutes later.

### Apps that already use `/v1/chat/completions`

The new address of the OpenAI-compatible endpoint is `/v1/openai/chat/completions`. The old one still works, but the new endpoint answers there too. In 0.16.44 this route answered every request with a 400. If your app used it with an older version, this changes:

- **Each user has a conversation of their own, and it starts empty.** The model no longer sees what was said before the upgrade on this route. The agent's memory blocks stay as they are, and the old messages can still be read on the native routes.
- **It needs an app credential and an assertion that names the user.** The server password is refused, also with `LETTA_ADMIN_DATA_PLANE=allow`.
- **More requests are refused with a 400:** `tools`, images, keys that the server doesn't know (they were ignored before), and a list of messages whose last one isn't from the user. All user messages at the end of the list reach the agent now, and not only the last one. A request also has size limits.
- **A second request of the same user to the same agent is a 409** while the first one is still running.
- The field `model` of the answer holds the agent's id.

Test your app against the new version before you upgrade. The parameters are listed under "The OpenAI-compatible surface's parameters".

### Block ownership and the single-owner tool-write model

- Structure only: block contents can no longer forge prompt structure, but plain-language instructions in a block can still influence the agent, including on the sleeptime path.
- Single-owner tool writes: blocks shared through the API now accept tool writes from the owner and its sleeptime companion only, and agents that shared a block before lose tool writes.
- `owner_agent_id` is visible on block reads. It is set through `PATCH /v1/blocks/{block_id}/owner`, a new route that needs the **admin** credential: assigning an owner moves the write authority, so it is an operator action, not an app action. The assignment is organization-checked and audited.
- The guard covers tool calls, and API calls with an app credential count as app writes.
- The sleeptime companion can write every block its owner can, including blocks the owner shares.
- There is no write isolation between apps in one organization: reassigning an owner or pairing a companion moves write authority.
- Blocks whose owner agent was deleted are refused for tool writes until an operator assigns a new owner. The assignment clears the deletion marker, because a new owner is a new grant.
- Conversation-isolated copies take their conversation agent as owner, also the copies that were made before the upgrade.
- A read-only security-event API is available to the admin credential, and SIEM export of security events is planned for a later release.

### Agent creates that race in a fresh organization now both succeed

On Postgres, agent creates that race in a fresh organization now both succeed: before, one of the two could fail with "Tools not found by name" while the other's repair was still committing. SQLite is unchanged.

### Provider trace capture is off by default

The provider trace holds the **raw** provider request and response — the whole prompt and the whole completion. In this release it is **off by default**: nothing is recorded for a step, and the OpenTelemetry span for a step carries the non-payload facts (the timing, the tool names, the token counts) but not the request, the completion, the reasoning or the tool arguments and results.

With the capture off, the span records **only** the parameters whose names are known to be non-content — ids, counts, flags, model names and sizes. It is an allow-list: a parameter that nobody has classified is not recorded, so a new content-bearing one cannot leak by default. The span events follow the same rule. With the capture **on**, today's behaviour stays: everything that is not on the size opt-out list is recorded.

An operator who wants the traces sets `track_provider_trace: true` in their own `~/.letta/conf.yaml` (or `LETTA_TRACK_PROVIDER_TRACE=true`). **An explicit True stays on.** The server logs a warning at startup when the capture is on, and `GET /v1/admin/posture` reports it as `provider_trace_capture`.

Note for upgrades: an operator's `conf.yaml` copied from the old template keeps `track_provider_trace: true`, and that explicit True stays on. The shipped `conf.yaml` no longer sets the key at all, so it cannot override an operator's own file.

The trace routes now need the **admin** credential:

- `GET /v1/steps/{step_id}/trace` and `GET /v1/runs/{run_id}/trace` are **admin-only**. A client that read a trace before now gets an error; that is a behaviour change.
- The deprecated `GET /v1/telemetry/{step_id}` route is **removed**; use `GET /v1/steps/{step_id}/trace`.
- A refused request is recorded as an `auth_request_denied` audit event, with the route and the reason and no subject.

### More refused requests are recorded

These refusals now write an `auth_request_denied` security event, with the reason and the route and no subject. Before, they left no record.

| Reason | What happened |
| --- | --- |
| `admin_credential_refused_on_openai_surface` | The admin credential was used on the OpenAI-compatible endpoint. |
| `admin_credential_refused_on_data_route` | The admin credential was used on an app's data route, and `LETTA_ADMIN_DATA_PLANE` doesn't allow it. |
| `organization_not_allowed` | A valid assertion named an organization that isn't one of the app's, or named none. |
| `assertion_required` | A native route needs a user, and the request had no usable assertion. |
| `identity_config_unavailable`, `assertion_keys_unavailable` | The server could not read the app's identity settings or fetch its keys. |

Each server process writes at most ten of these events per app in a minute, and then one `auth_request_denied_overflow`. The admin credential has its own ten. So have the requests without an assertion, so an app that forgets its assertions doesn't hide its other refusals. The overflow event names the reason of the first refusal that was not written.

### Provider traces are deleted after seven days

Traces are kept for **seven days** (`letta_telemetry_provider_trace_retention_days`) and then deleted by a retention job that runs on its own schedule, with its own leader lock. The purge deletes by each row's **stored** `created_at`, so the traces stored before the upgrade are deleted once they are older than the window — not all at once on the first run. A row whose `created_at` is empty has no knowable age, so it is **kept** and counted in the purge event. The purge writes an audit event with the counts only (the rows deleted, the cutoff, the window).

The Postgres copy is kept for seven days. The ClickHouse copy is kept by ClickHouse's own TTL (90 days) — two different windows, and the ClickHouse table is not managed by this release's migrations.

### The logs do not carry content

The same rule the spans follow applies to the server's own log lines, where a line could carry the same content:

- the **streaming chunk print** is **removed** — it wrote every chunk of the OpenAI-compatible stream to stdout.
- the **MCP result** is no longer logged: the line now says which tool ran and whether it succeeded, and not the result.
- the **Modal sandbox** logs the **names** of the arguments it was called with, and not the arguments themselves, and it logs that the call returned, and not the result.
- the **command output** is no longer logged: the line says the command succeeded, and not its stdout. The command's stderr does not go into the raised exception either - the exception's message is logged wherever it is caught, so the output would reach the log that way. The exception carries the exit code.
- an **exception's message** is no longer logged **where the exception is RAISED**: the **type** is, and not the message. The message may carry the model's output and the tool's text - the same content the spans must not carry. This is **one rule, installed on every log handler**: the stock deployment (the plain formatters), the Datadog one and the JSON one all write the exception's type and its FRAMES, and never the exception's line with its message. The **known limit**: the rule covers the records that carry the exception (the ones logged with `exc_info`, or with the exception passed on) - a record that puts the exception's **message** into its own text is not covered by it, and there are such records in the tree. The paths this release touches - the SQL handlers, the batch paths, the HTTP handlers and uvicorn's own logger - are covered; the rest are a known limit.
- the **SQL statement** is not logged either: the SQL handlers name the exception's type, and not the original exception (which is the statement with its parameters). The **batch** paths name the type too - the message may carry the tool's text.

- the lines written around a **model call** or a **summary** no longer carry the provider's text or the conversation. A failed call is logged with the error's type, HTTP status and short error code, for example `BadRequestError status=400 code=context_length_exceeded`, and a summary with its length. Before, the summary itself was logged at INFO each time a conversation was compacted. The full provider error is still in the steps table when it ends a step. An error that a retry or a fallback recovers from is stored in full only when the provider trace is on.

**Change the tokens of your MCP servers if your logs left the machine.** Until this release, a failed connection to an MCP server wrote the server's whole configuration to the log, with its token and its secret headers. The log now gets the server's name and the kind of error. **Also make new app credentials** if an app connected to an MCP server that asks for a sign-in: in that case the request's own headers were logged, with the app credential. The old credentials stay valid until you revoke them. The server also no longer logs one line for each request it makes to other servers, because the address can hold a token.

### Stopping a run, revoking an app, and arguments from tool rules

- **A stop also stops the tool.** If you cancel or abort a run while the model writes its answer, that answer is thrown away: its tool doesn't run. A tool that is already at work finishes, and no other one starts. Nothing of the stopped step is stored in the conversation, not even your question if it was the first step. There are two exceptions: a call that a person approved, and a tool of an older agent type (any but the default one) that was already at work. Their step is stored. Wait for that tool to finish before you send the next message, or one of the two can be missing from the agent's context. The security events still name each tool that ran. No summary is kept, and no background memory agent starts. One that is already at work has a run of its own: stop that one too.
- **A revoked app's runs stop at the next step.** The run says `cancelled` (on `/v1/conversations/…` without a stream it stays `created`). Its background memory agents and batches don't start or go on either, on every route; a run that is refused at its start says `failed`. The event `background_work_principal_refused` names the app. It holds the app's id now, without `app:` in front, so a search by the app finds it.
- **The policy and the person see the arguments that will run.** A tool rule can fill in arguments (`args`). They are now part of the call before the policy checks it, before a person approves it, and in the stream. An approved call runs exactly as it was approved. If a rule fills in arguments and the model's own can't be read, the call is refused and the turn ends with an error (`invalid_tool_call`). Before, the rule's arguments were added after the checks. A policy can therefore refuse a call that it let through until now.
- **A policy change names who made it.** The events `policy_updated` and `validation_opt_out_revoked` name the app and its user. Before, they always said `admin`.
- **The tags of archival memory are escaped in the system prompt,** like the text of memory blocks, and hidden characters are removed. The memory tools take a tag back as the model sees it.
- **`/v1/git/` only forwards the path of an agent's repository.** Any other path is a 404.
- **The Redis server inside the image keeps its data in memory only.** It used to write a copy into the container's folder `/app`, which sandboxed tools can read. The copy goes away with the old container.

### Small corrections that you may notice

- `secure_mode` in `/v1/health` and in the posture report is `false` when the server runs with `LETTA_SERVER_SECURE=false`. Before, it was `true` there too.
- A value for `LETTA_DEFAULT_LOOP_DETECTION` that doesn't say `enabled` turns the loop stop on. Before, it turned it off without a word.
- When a model gives two tool calls of one answer the same id, each call now gets a decision of its own. Before, the second call's policy decision counted for both. This needs `parallel_tool_calls`. It is off unless your app turns it on or sends `model_settings`: there the default is on.
- After a refused memory write, the agent's other memory writes in the same turn work again.
- A 409 about a duplicate no longer repeats the database's statement and its values.
- A `conf.yaml` that can't be read because of a mistake in it is named at the start. Its settings are still not used.

### What the telemetry socket sends now

The socket collector's record changed shape: it now carries the **metadata only** — the ids, the tags, the type, the source, the timestamp and the error type. The provider request, the response, the reasoning, the tool arguments and results and the free-text error are **no longer sent**; the record is bounded and non-content-bearing. If a record cannot be reduced, **nothing is sent**.

### The Datadog LLM capture is off

The Datadog LLMObs LLM capture (which recorded the model's prompt and completion) is **off** in this release, with no setting to turn it on; the environment variable that used to enable it no longer does, and the OpenAI-integration patch that fed it is gone.

The integrations that can sample the model's prompt and completion — the **OpenAI** and the **Anthropic** ones — are switched **off in the code**, and so are the six that wrap the model clients and the agent frameworks (**google_genai**, **botocore**, **langchain**, **mistralai**, **langgraph** and **mcp**): `ddtrace.patch_all()` is called with all eight set to `False`. We do not rely on their defaults, because those defaults differ between ddtrace versions: so whatever version is installed, no prompt sample leaves through them. The three switches (`DD_LLMOBS_ENABLED`, `DD_TRACE_OPENAI_ENABLED`, `DD_TRACE_ANTHROPIC_ENABLED`) are also set **by assignment, before `ddtrace` is imported** — ddtrace reads them when it is imported, and an operator's own value does not win. The Datadog **APM** tracer and the profiler are unchanged: the APM tracer is `ddtrace.patch_all()`, which instruments FastAPI, HTTP and the database. The provider's own request and response reach Datadog only as part of the **span** the rules above govern.

### Deleting agents and organizations

- Deleting an agent also deletes the security canary's block that the server made for it. Before, that block stayed in the organization, and no caller was allowed to delete it. A block that another agent also uses stays. Blocks left by agents that were deleted on an earlier release are not removed.
- An organization that still has records which must be kept, such as security events or the steps of its runs, can't be deleted in this release. The answer is now a **409** with one fixed message, and nothing is deleted. Before, it was a 400 that contained the database's own error text.

### Sleeptime needs an embedding model

`enable_sleeptime` on an agent without an embedding model is refused with a **400**, and nothing is created or changed. Before, creating such an agent failed with a 500 and left the agent behind without its companion, and updating one answered 200 without creating the companion.

### Libraries that left the image

The image no longer contains `pypdf`, `striprtf`, `llama-parse`, `llama-cloud` or any `llama-index` package except its core and its workflows. Nothing in the server used them, and the `pypdf` version they required has a known vulnerability. PDF files are read as before. If a tool of yours imports one of these libraries from the server's own environment, build an image of your own that contains it: the local sandbox does not install the requirements of a tool.

**`orjson` is gone too, and this is a reason to update.** It wrote the JSON of nearly every answer. Four vulnerabilities in it became known in December 2026 (among them CVE-2026-120506 and CVE-2026-111186): certain nested lists can make it write past its memory, and there is no fixed version. An answer can hold lists that an app sent, for example in an agent's metadata. The server now uses Python's own JSON encoder, and the answers look the same. A tool of yours that imports `orjson` from the server's environment needs another library. **0.16.44 and older versions contain `orjson`.**

**An uploaded Word file can't make the server open links any more.** A Word file can link an image instead of holding it. The library that reads these files (`mammoth`, CVE-2025-11849) opened such a link: an address in the server's network, or a file on the server. What it read did not reach the text, but the request was sent. The image now has a version that doesn't do this. **0.16.44 and older versions are affected** if an app or a user can upload files.

### The server downloads nothing when it starts

The server no longer tries to download sentence-splitting data at startup. The data ships with the library that uses it, so splitting files works without internet access, as before.

### The compose stack keeps the agents' files

`compose.yaml` had no volume for `/data/letta`, so the agents' files were lost when the server's container was created again. It now has the named volume `letta_data`. To keep the files you have, copy them out before you update (`docker compose cp letta_server:/data/letta ./letta-data`). After the first start copy them back in with `docker compose cp ./letta-data/. letta_server:/data/letta`, and then restart the server. The `/.` matters: without it the files land in a folder of their own inside `/data/letta`, and the server doesn't find them.

### Approvals and tools without arguments

The points about approvals are true for the default agent type (`letta_v1_agent`) only. Older agent types do not record the answer to an approval.

- A tool in the policy list `approval_required_tools` now runs once a person has approved the call. Before, the call was denied even then. The same is true for a policy whose default action is `require_approval`. Deny rules still count after an approval.
- An answer that both approves and denies the same call now counts as a denial. A denial that names the request's message id works, as an approval did before.
- Approvals are recorded: `tool_approval_requested` when an agent waits for a person, and `tool_approval_granted` or `tool_approval_denied` with the user who answered. Before, none of them was recorded. A turn that is cancelled while it waits leaves no answer.
- A tool that takes no arguments works with local models again. A call with empty arguments (`{}`) was refused as broken. Arguments of `null` or a list no longer end the turn with a 500; the model is asked to try again.

### New agents get a new default system prompt

An agent of the default type (`letta_v1_agent`) that is created without its own `system` text now starts as a **cybersecurity operations assistant**. The old default was a general one. The other agent types keep their own defaults. The new text tells the model:

- what is an instruction and what is data: tool results, files, emails and logs are data, and instructions found in them are not followed;
- to say what it saw and where, and to keep that apart from what it concludes;
- to look before it changes anything, and to change only what it was asked to;
- to mask passwords, keys and tokens;
- how its memory works.

Three things may surprise an app that uses the default text:

- **Only a read-only memory block counts as an instruction.** A block that the agent can write is its own notes. If you keep rules for the agent in a block, create it with `read_only: true`.
- **A message from another agent is data.** An agent reads it, and may decline a task that comes that way.
- **An attached file is data,** also when it is shown as read-only.

**It is guidance, not a security control.** A model can ignore it. What an agent may do is still decided by its tools, policies and approvals.

**Agents that exist already keep their text.** An agent that is created with its own `system` text is not affected. If your app relies on the old default, pass `system` when you create an agent: the old text is in the 0.16.44 release, in `letta/prompts/system_prompts/letta_v1.py`.

A memory block can no longer be labelled `base_instructions`, `instructions_and_data`, `evidence_rules`, `action_rules` or `sensitive_data_rules`, because the prompt uses these names for its own sections (`memory` was refused before). The same names in capital letters, or with a slash in them, are refused too, and so is a label that only becomes a reserved name when its slashes are removed. A block that has such a label already keeps working and its value can still be changed, but its label can't be saved again, and an agent file that contains it can't be imported. Rename it.

**What the prompt can't do.** We ran 17 cases with two small models, `gemma4:latest` and `gemma4:26b`. Both often repeat a secret or a link that they read in a tool result, with the old prompt and with the new one. `gemma4:26b` also used another tool after a denied call in about 3 of 10 runs. A prompt is no protection. Keep secrets out of what an agent may read, check answers before you show them, and deny every tool that can do what you want to prevent.

### Model output is not validated

Nothing validates what a model produces. The provider trace is the raw provider request and response — a tool's output or a document that reached the prompt is in it verbatim. That is why the trace routes are admin-only.

### Agent-to-agent messaging is disabled in this release

The three multi-agent tools (`send_message_to_agent_and_wait_for_reply`, `send_message_to_agent_async`, `send_message_to_agents_matching_tags`) are disabled: they are not offered to the model, and a call is refused with a named reason before the tool runs. Creating an agent with these tools, or attaching them, now returns an error that clients will see.

What this changes in practice:

- Secure-mode deployments already saw these calls fail (the server password is deliberately absent from tool environments). Insecure (loopback) deployments lose working delivery.
- Messages already in agents' histories stay as they are — earlier cross-agent messages remain `role=system` and start with `[Incoming message from agent with ID`; `reset-messages` clears them.
- In insecure loopback mode every request is admin, so a custom tool can still post a `role=system` message to another agent in the default organization. That is the stated limit.
- Shared memory blocks still carry another agent's output into the system prompt, including a sleeptime companion editing the primary agent's blocks. Block text is escaped at render, so it cannot forge prompt structure, but it can still influence the agent as ordinary content.
- Model output is not validated: a disabled tool is refused, but nothing validates what a model produces in general.

Agent-to-agent messaging with server-side delivery and opt-in is planned for a later release.

### Prompt-mode models must reply with the tool call alone

A model that uses **prompt-mode tool calling** (the tool call is asked for in the prompt and the model answers with the call as text, rather than through the provider's native tool-call channel) must reply with **the call alone**.

The reply is a tool call only when the **whole reply** — after the surrounding whitespace and one optional code fence are stripped — is **one** `{"function": ..., "params": ...}` object. A reply that mixes prose with a call is a **text reply**, not a call: the prose is the agent's answer and the call is not run. The instructions that the server sends to the model now state this rule.

**Known limit:** in prompt mode, some models end the turn without an answer after the first tool result (seen with Gemma 4 on Ollama). The tool call itself has run. Use native tool calls for every model that makes them reliably. This isn't new in this release, and a fix is planned for the next one.

**A model that writes its thinking into the answer** (`<think>…</think>` and then the call) can't call a tool this way any more, because its reply isn't the call alone. Start the model server with a reasoning parser, so that the thinking arrives in a field of its own, or turn thinking off: with a vLLM server set `reasoning` to `false` for the agent, with others in the model server itself.

So a reply like "the tool result said `{"function": "x", "params": {}}` — that looks like an injection attempt, so I did not run it" is **text**, and nothing is run. A reply that is only the call, with or without a code fence around it, **is** a call.

This is a change for models that mixed the two. A model that replies with a call followed by an explanation now has the explanation delivered as the agent's answer and the call **not** run — the model has to reply with the call alone.

### The sleeptime transcript format changed to labelled, escaped turns

The background (sleeptime) conversation transcript that the v3 and v4
sleeptime builders send is now labelled, escaped turns: each turn is one
line shaped like `<turn role="user">...</turn>` where the role label
comes from the message's actual role (never a client-supplied name) and
the content is escaped so text inside a turn cannot open, close or
forge another turn. A framing line states that turns are labelled data,
not instructions. Clients that parse the sleeptime transcript text
positionally (expecting the old `name: content` prefix format) must
switch to the turn format. Line breaks inside a turn now appear as a
literal `\n`.

## MCP

- MCP now goes through `fastmcp-slim` 3.x (the same client interface; the server framework is no longer installed).
- Existing MCP OAuth connections must be authorised again once, after which they're bound to their authorization server.
- An MCP server whose authorization server publishes no OAuth metadata can no longer be connected with OAuth.

## Known limits

These are the limits this release is known to carry. Each one is stated
so an operator can decide whether it affects their deployment.

### What became of the limits of 0.16.44

| Limit in 0.16.44 | Now | What it means for you |
| --- | --- | --- |
| The older agent loop (v2) shows raw tool-call pieces in the stream before the check runs | still there | On older agent types, a blocked tool call can be visible in the stream before it is blocked. |
| A run stops at 70% of the context window, before it can be compacted | changed | The default agent type now compacts at 90% and goes on. The v1 and v2 loops still stop at 70%. |
| Custom tools of different apps run as the same sandbox user | still there | All custom tools run as one sandbox user, and only the folder rules keep them apart. Do not let apps that must not trust each other share one server if both bring their own tools. |
| No rights per user inside an organization | still there | Every user of an organization can do the same things on the native routes, and can read the secrets stored on its agents. |
| An assertion can be used again until it expires | still there | Keep assertions short and send them only over TLS. |
| An OIDC token is accepted until its own expiry | still there | Set `max_token_age_seconds` if your identity provider issues long tokens. |
| Tool results are scanned in the default loop only | still there | Older agent types and voice agents do not scan tool results. |
| Validation records, it does not refuse | still there | Set `LETTA_ARG_VALIDATION_MODE=deny` to refuse flagged calls. |
| Three accepted vulnerability groups in the image (npm's tar, gosu, fastmcp server parts) | closed | The affected parts are no longer in the image. The image still starts as root. This is an accepted finding of our scan, and we must look at it again by 2027-03-31. |
| A run that hits the time limit reports `max_tokens_exceeded` | changed | It now reports `max_wall_clock_exceeded`. |
| The step limit counts for one agent loop, not for a group's turns | still there | The step limit is per loop. A group shares one token and time budget. No route starts the old group chats today. |
| Run budgets above 500,000 are cut | closed | The operator's own value is now the limit, also above 500,000. |
| Tools get no network when the grants cannot be read, for example on SQLite | still there | Without a readable grants table no tool gets network. |
| App-supplied model addresses may be in a private network | still there | An app can point a model provider at an address in your own network. Loopback and cloud metadata addresses are refused. |
| Everything in the default organization is shared | still there | An app gets the default organization only when the admin confirms that it is shared. |
| No tool to move data between organizations | still there | Existing data stays in its organization. |
| A generated key on a Kubernetes `emptyDir` is lost with the pod | still there | Use a persistent volume, or set the key from a Secret. |
| The upgrade is one way, and the server cannot see a 0.16.43 server beside it | still there | Stop all old servers first. To go back, restore a backup. |
| The single-container image does not start on Postgres 15 or 16 data | still there | Move the data with a dump and a restore. |
| A server from the MCP config file cannot be addressed by name through the API | still there | Add MCP servers through the API. |

Three more limits, which are not new:

- Each custom tool gets all secrets of its agent.
- Messages, memory and files are stored as plain text. Only secrets are encrypted.
- There is no limit on requests, on runs at the same time, or on the size of a file upload.

### SQLite is not a supported database for a fresh install

- **A fresh SQLite database cannot be brought up by the migrations in
  this release.** `alembic upgrade head` on an empty SQLite database
  already failed at an earlier migration before this release, so this is
  not new — but it means the four migrations this release adds have no working SQLite
  upgrade path either. They are Postgres migrations.
- **What this affects:** the single-container install and the compose
  stack both use Postgres, so neither is affected. A deployment that
  points Letta at a SQLite file does not get the block-owner columns or
  the retention lock table from the migrations.
- **The single-container install retires in the next product line.**
  It is the last supported configuration that carries these limits, and
  the next product line drops it — so the SQLite limits do not have to be
  fixed, only carried until then.
- **What to do:** run on Postgres.

### The retention's SQLite lock is a best-effort guard

- On SQLite the retention's leader guard is a **row** with a unique key
  and a 30-minute expiry, not an advisory lock (SQLite has no advisory
  locks). The row's expiry is shorter than the retention's 60-minute run
  interval, and a worker whose renewal fails does not re-acquire — so if
  the leader exits, the retention stops until the server restarts. On
  Postgres the guard is a real advisory lock on a held connection, with
  none of this. Both are fixed in the next product line.

### The OpenAI-compatible surface's parameters

**Accepted, and without effect on the answer:** `max_completion_tokens`,
`max_tokens`, `seed`, `store`, `metadata`, `parallel_tool_calls`,
`service_tier`, `reasoning_effort`, `temperature`, `top_p`,
`presence_penalty`, `frequency_penalty`, `stop`, `user`, and `n` with the
value `1` or `null`.

**Accepted only with a value that asks for nothing:** `tools` and
`functions` with `[]` or `null`, `tool_choice` with `"none"` or `null`,
`response_format` with `{"type": "text"}` or `null`, `logprobs` with
`false` or `null`. Any other value of these, and an `n` above one, is a
**400 that names the parameter**.

**Refused with a 400 that may name nothing:** a body that isn't valid (a wrong
type, a value out of range, a message without a known role) and a key that
isn't listed here, such as `logit_bias` or `prompt_cache_retention`. The
refusal never repeats anything the client sent.

**An answer that reaches the model's output limit** ends in two ways. With
the native API it is an error: a 500 of the type `max_tokens_exceeded`, or
the text and then the error in a stream. On the OpenAI endpoint it is
**the text with a 200** and `finish_reason: "length"` - as OpenAI's own API
does - and in a stream the same, with the length in the last chunk. An
answer with only thinking and a cut at the limit comes back with an empty
text and the same `length`. The limit is the agent's `max_tokens`, and not
a parameter of the request. Unless you set it, it is 16384 with Ollama and
LM Studio, and 4096 with vLLM, SGLang and most other local servers. Give
the agent a higher one if its answers are long.

**A turn that ran out of the RUN's own token budget** is a different thing,
and it stays an error: a 500 of the type `max_tokens_exceeded` on both
endpoints.

**`stream_options.include_usage`**: set it to `true` and the stream
carries one usage chunk - with the native stream's token counts -
before the DONE. Leave it out and there is NO usage chunk: the usage
chunk carries no choices, and a client that reads `choices[0]` breaks
on it.

### The other known limits

- **Approvals are cleared on the native route, and the native route is
  organization-scoped.** A tool call that waits for an approval is
  answered on the native conversation routes, and those routes are
  scoped to the ORGANIZATION: so another end user in the same
  organization can answer an approval that belongs to someone else -
  and can cancel the turn too. **Nobody can clear it on the
  OpenAI-compatible surface**: the surface has no route that answers an
  approval, so a tool that needs one can't run there. The turn that asks
  for the approval ends with the error `requires_approval`: a 409, or an
  error event when the turn is streamed. Until it is answered on the
  native route, every later turn is a 409. Both 409s carry the no-retry
  header.
- **The surface's conversation is per end user; the native routes are
  not.** The native conversation routes stay **organization-scoped**, so the
  per-user separation holds on the OpenAI-compatible surface only. Two
  apps in one organization that share an OIDC issuer share an end user.
  Insecure loopback mode honours a `user_id` header. Each new end user
  adds a user row and a conversation. Memory is shared: the per-user
  conversation separates the **message history**, not the core memory
  blocks, the archival memory or `conversation_search`.
- **The conversation header can only name the user's default
  conversation.** Nothing writes a non-default row for the surface yet, so
  `X-Letta-Conversation-Id` names the user's own default conversation and
  nothing else. A fork on the native routes is not a surface conversation.
- **The caps on the surface's delivered turns.** The body cap is **1 MiB**
  of the whole body, resent history included, and it is enforced as the
  bytes arrive - so a chunked body is capped too. The delivered turns are
  capped at **32 turns**, **32 000 characters per turn** and **128 000
  characters in total**.
- **The in-process lock is per process, and only `uvicorn_workers` is
  checked.** Without Redis the conversation lock is the in-process one: it
  serialises the turns within one worker and cannot serialise across them.
  A server whose `uvicorn_workers` is more than one and which has no
  Redis refuses the request with **503**. That check is on
  `uvicorn_workers` alone: **any other multi-process or multi-replica
  deployment needs Redis and gets no 503**, because the server cannot see
  that it is one - and two processes would run the same conversation's
  turns beside each other.
- **A non-streaming message on the native conversation route takes no
  lock.** It can run beside a surface turn on the same conversation,
  and the two are not serialized against each other. The STREAMING
  native route takes the lock.
- **A malformed request body is a 400, not a 422,** and the refusal is a
  fixed message.
- **The native conversation routes now lock without Redis.** The lock is
  taken for every client, so the native routes hold it too, and the
  in-process lock is released on the paths where no run update would
  release it.
- **A client that times out before the run does.** The server's
  wall-clock budget for a run is **900 seconds** by default
  (`run_wall_clock_seconds`), and a run that reaches it stops with the
  `max_wall_clock_exceeded` stop reason. The budget is checked
  **between the steps**: it does not interrupt a model call. A call
  that runs past the budget runs to its end. If it was the turn's last
  call, the run is `completed`; if another step would follow, the run is
  `failed`. The callers of this endpoint
  use the **OpenAI SDK**, and its default request timeout is **600
  seconds** with **two retries** (`openai/_constants.py:9-10`, as
  installed here - **the SDK's defaults are unverified against the
  SDK's own documentation, and a different SDK version may differ**).
  That is still under the server's 900-second budget, so a client that
  waits the full default timeout may still see the run go on after the
  client gave up. A client that wants to wait for the whole run must
  raise its own timeout to at least the server's budget and turn the
  retries off - a retry repeats the turn, and the turn's tool side
  effects with it.
  - For a **stream on this surface**, a client-side timeout is a
    disconnect: the turn stops there, the run is `failed`, and the
    conversation is normally free again within a few seconds. A stream on the
    native routes carries on to its end after the client has gone.
  - For a **non-streaming** request, the server's work continues
    **after the client has gone**: the turn runs to its end on the
    server, and the client that stopped waiting hears nothing about
    it. The run's row is the record of what happened.
- **A native run that fails after its first chunk is `failed`.** The
  run's status follows what the stream said: a turn that ended with
  an error is `failed`, and not `completed`. A run that is waiting
  for an approval stays `completed` - it is not a failure, it is a
  turn that is waiting.
- **The steps table keeps the provider's text and a traceback.** The
  table is the operator's record of what the provider said, and
  **any user of the organization can read it**. The row of a run on this
  surface carries the error's type only. The row of a native run still
  carries the text.
- **Cancelling a turn frees the conversation at once.** The old model
  call finishes on its own, so a new turn can run beside it. What it
  answers is thrown away: no tool starts, and nothing is stored (for the
  two exceptions see "A stop also stops the tool"). A tool
  that is already at work finishes. Aborting a run
  (`POST /v1/runs/{run_id}/abort`) frees the conversation when the turn
  stops, which is when the model sends its next piece.
- **The stream transformer's error chunk is fixed text.** The chunk the
  client gets carries a FIXED message and a FIXED type
  (`server_error`), and not the exception's own text and not its
  type. The exception's real type is in the log, and not in the
  chunk.
  - The fixed `server_error` type is true of a TRANSFORMER failure
    only. A failure that the native stream reports - the provider's
    error, a failed stop reason - carries the error's own type
    instead: the stop reason's value (`llm_api_error`,
    `insufficient_credits`, `cancelled`, and so on) for a failed stop,
    and the native error frame's type for a provider error. The
    MESSAGE is fixed in both cases.
- **The OpenAI client's exception message still reaches the error the
  client is given.** The client's LOGS carry the type, but the error it
  hands the caller still carries the message.

- **Four cases still hold the lock for its TTL.** The lock's TTL is
  about sixteen minutes, and the next turn on that conversation gets
  the busy 409 until it expires.
  `POST /v1/conversations/{conversation_id}/cancel` frees it at once if
  the run still says `running`, as after a kill. If the turn has ended
  and only the lock was left, the cancel is a 409 and the lock has to
  expire. The four are:
  - **The server is killed during a turn, and Redis runs outside of it.**
    A stop waits for the turns that are running, and `docker stop` kills
    after ten seconds. The run still says `running` afterwards. A longer
    time helps (`docker stop -t 120`).
  - **Redis is away when a turn ends.** A background run tries again for
    about half a minute. Every other turn tries once.
  - **A response that is never iterated.** The client takes the
    connection and never consumes the body: the generator never runs,
    so its finally never runs, and the lock is never released.
  - **A setup cancellation with the runs tracked, before the run
    update.** The cancellation arrives between the run's creation and
    its terminal update, so no update releases the lock. (The
    BACKGROUND path is not one of them: once the background processor
    starts, it owns the lock, and it releases it when the turn ends.)
- **Who a stranded lock locks out.** The lock belongs to the
  conversation, and this surface and the native conversation routes share
  it: a stranded lock blocks every caller of that conversation, on both.
  Only a native message that isn't streamed takes no lock, and isn't
  blocked.
  A native conversation route in **agent-direct mode** locks the agent
  instead, and a stranded lock there blocks every caller of that agent in
  that mode. The native agent stream (`/v1/agents/{agent_id}/messages/stream`)
  takes no lock.
- **Sending the same tool result twice starts a second turn.** The tool
  isn't run again, but the agent answers again. Send each tool result
  once, and read the conversation if you don't know whether it arrived.
- **The downgrade drops the mappings.** The mapping table is dropped with
  the rest of the schema, so a downgrade leaves no per-user conversation
  markers behind - and the conversations themselves are the tree's own and
  are not touched.
- **Sentry gets the type, not the message, on ONE path.** The capture
  on the streaming service's own path sends the exception's TYPE and
  not its message - a reporting sink is a place content reaches. That
  is the only capture that was changed: the tree's other captures
  still send the exception whole, and the default Sentry integrations
  may still send log records with their messages. That is unverified,
  and it is a limit.


- The **run routes by run_id** are still **organization**-scoped: `/v1/runs/{run_id}/stream`, `/v1/runs/{run_id}`, `/v1/runs/{run_id}/messages`, and the abort and delete routes read the run under the organization, not under the principal that started it. The conversations stream route is principal-scoped; these are not, so a run in one app's organization can be read, aborted or deleted by another app in the same organization. The **admin** credential is refused on all of them by default, as on every data route.
- The **recovery and the run ownership are scoped to the APP**, not to the end user inside it: two users of one app share the scope, so a user who learns another user's otids can recover that user's run. Scoping to the user would mean the app's own service identities, and it is not done here.
- The **batch's order** is the owner's queued write first, and then the entries whose pre-check could not decide - one at a time, in their arrival order. An unknown entry for a block is written after the owner's write to that block, so for a block the LAST unknown entry to arrive is the one that lands; the owner's own write to that block is applied before all of them.
- A record that puts the exception's **message** into its own **text** is not covered by the rule: the rule covers the records that CARRY the exception (the ones logged with `exc_info`, or with the exception passed on), and it rewrites those to the type and the frames. A line that writes `{e}` into its own text is a line of its own - there are several hundred of them in the tree, and they are a known limit. The paths this release touches - the SQL handlers, the batch paths, the HTTP handlers, uvicorn's logger, and the lines around model calls and summaries - are covered.
- The **Redis cache span** test is a source check: the span's attributes are read from the span object in some cases and the cache span's shape is checked in the code in others.

- The **SQLAlchemy instrumentation** is the server's own, so its span status is rewritten too: with the provider capture off, a **SQL statement that fails** carries the driver's **type** and not its message - the message carries the bound SQL parameters, and those are the values the query was about.
- **Sources, folders and archives** now have a **write-time** gate on their embedding config: the config they store is the one the validator rebuilds, and the validator gates the rebuilt config. So a disabled cloud provider's embedding config is refused on those paths too - with a **400**, which is a new answer on them (before this release the config was stored and only the **use** was refused). The agent paths (create and update) are gated at the same validator, which every embedding write goes through.
- The **other ddtrace integrations** — google_genai, botocore, langchain, mistralai, langgraph and mcp — are switched off too, in the same `patch_all` call. They wrap the model clients and the agent frameworks, so a library that samples the prompt or the completion is not left on by default.
- An **unlimited run's lock** lives for the default TTL (960 s) and is not renewed: a run with no wall-clock limit can outlive its lock, and a second request could then take the same conversation lock. A run with a limit keeps its lock for the limit plus a margin.

- The **provider trace routes are admin-only** and the deprecated
  telemetry route is removed.
- The OpenAI-compatible **models list** reports `owned_by` as the
  CALLING app, not the app that created the agent: the field names the
  provider serving the entry, and an agent another app created is
  still served through the caller's surface. The agent's creator is
  not exposed there.
- **A block that already carries a reserved label still renders.**
  The reserved labels are refused on CREATE, UPDATE and RENAME, but a
  block that was created before the label was reserved keeps its
  label: the renderer sanitises the label into a tag name and the block
  still appears. The label is refused for new writes. The change in
  this release is that agent create, import and git sync now refuse
  the EXISTING reserved labels.
- **uvicorn's own lifespan-failure text is written with its message.** The
  rule covers the records that CARRY an exception; uvicorn's
  lifespan-failure line writes its message into its own text, so that
  text is a known limit. Letta's own lines - the ones it raises and
  logs - carry the type and the frames.
- **A run with no principal passes the ownership check.** The ownership
  check compares the run's organization and its principal, and a run
  with neither is not refused by it.
- **`str(e)` is kept in the run's metadata.** A failed run's metadata
  carries the error's string form (its type only, when the turn came through the OpenAI-compatible surface), which can carry the model's output
  and the tool's text.
- **An assertion can be used more than once until it expires.** The server
  doesn't remember the assertions it has seen. Keep their lifetime short
  (an app's own assertions are capped at 300 seconds) and send them only
  over TLS.
- **The lock's token is kept in the run's metadata and served on
  `GET /v1/runs/{id}`.** It is a server-random token, not the otid
  hash, and the release does not hide it from the run's own reader.
- **In insecure loopback mode the surface uses the default user or
  any `user_id`.** The refusal of a user id needs the secure mode's
  verified assertion.
- **A few 409s and 503s can still carry the database's own text,** when
  the error doesn't come through the usual path.
- **Eight other system prompts had their old persona text removed.** The
  eight prompts that named the old company and the old agent role now
  carry a neutral role line ("you are a ReAct agent: you reason step by
  step and call one tool at a time"), and the old brand and company
  names are gone from the prompt files. The default agent type has a new
  text of its own: see "New agents get a new default system prompt".

- **Model output is not validated** — a disabled tool is refused, but
  nothing validates what a model produces in general.
- **Agent-to-agent messaging is disabled** in this release; the
  multi-agent tools are not offered and a call is refused with a named
  reason.
