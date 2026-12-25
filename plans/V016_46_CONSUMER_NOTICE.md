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
`failed`; on the OpenAI endpoint the answer that came is returned with
**200** and `finish_reason: "length"`.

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

## The known limits

The limits of 0.16.45 are in
[plans/V016_45_CONSUMER_NOTICE.md](V016_45_CONSUMER_NOTICE.md), and
they still hold. The two that this release changes:

- **A cut-off answer ends the turn**, and the run is `failed`. It is
  not an error the caller has to interpret: the stop reason says
  `max_tokens_exceeded`.
- **A tool that the caller runs ends the run**, and its result comes
  back in a new turn. If the call was cut off, it is never handed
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
