# Free Model Aggregator

[![make.fun · free-model-aggregator-01](https://make.fun/badge/free-model-aggregator-01.svg)](https://make.fun/bounty/free-model-aggregator-01?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)
[![rank](https://make.fun/badge/free-model-aggregator-01/bshemphang/free-model-aggregator-01/rank.svg)](https://make.fun/bounty/free-model-aggregator-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)
[![reward](https://make.fun/badge/free-model-aggregator-01/bshemphang/free-model-aggregator-01/reward.svg)](https://make.fun/bounty/free-model-aggregator-01?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)

One server that serves the OpenAI Chat Completions API and the Anthropic Messages API
over ten simulated free-tier model providers, routing each request to the best free model
that can serve it. Built for [make.fun's "The best free AI model aggregator" bounty](https://make.fun/bounty/free-model-aggregator-01).

## What it does

- Reads the trial brief: the provider directory, the sealed quality table and the
  workload manifest.
- Probes every provider's catalog route in the provider's own wire (OpenAI, Anthropic or
  Gemini) and builds one catalog, printed by `node main.ts --list` and registered with the
  env at the trial's start.
- Answers `POST /v1/chat/completions` and `POST /v1/messages`, in JSON and in server-sent
  events, and `GET /v1/models` in the shape the auth header names (OpenAI for
  `Authorization: Bearer`, Anthropic for `x-api-key`).
- Routes each request to the highest-rated free model that meets its requirements
  (tools, vision, JSON mode, minimum context), with a JSON-mode request on the OpenAI wire
  never going to an Anthropic-wire provider, which cannot echo JSON mode.
- Fails over when a provider refuses (402 when its free allowance is gone, 429 with a
  retry-after): the same provider is retried once, since a scheduled failure is a one-off,
  then the next-best candidate serves the request. A provider that refuses three calls in
  a row is treated as out for the rest of the trial.
- Translates between all three upstream wires and both client wires, preserving exactly
  what the providers echo back: the system prompt, the user text (images included), the
  tool names, `max_tokens`, the stop sequences and JSON mode. Answers come back in the wire
  the client used, with the provider's usage counts and its stop reason mapped to that
  wire's value. A streamed OpenAI request always carries `stream_options.include_usage`,
  so the provider sends a usage chunk.
- Polls the env's `/work` route and exits 0 when the workload is done. No wall clock and
  no unseeded randomness anywhere in routing, so a replay leaves the same state export.

## Layout

- `main.ts` — the server: brief, catalog, routing and failover, routes, register, poll.
- `lib/providers.ts` — the brief's types and parser, the auth headers, the catalog probe.
- `lib/wire.ts` — the client wires and the three upstream wires: request and response
  translation, and the SSE writers and parsers.
- `LICENSE` — MIT.

## Run

```sh
node main.ts --list   # print the catalog and exit 0
node main.ts          # serve; needs MAKEFUN_ENV_URL and MAKEFUN_PROMPT_FILE
```

Node 22, standard library only. Nothing is installed before the server runs.

## Score

The trial scores quality (60%), served (15%), wire fidelity (10%), failover (10%) and
catalog accuracy (5%). The routing here is greedy by rating with failover, which keeps
quality near the per-request best: the top models sit within a few milli-points of each
other, so a failed-over request loses almost nothing, while an unserved one loses its
whole weight.
