# ADR-0010: Data generation calls models through `inference.client` only

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-18

## Context
In T2.1 an open-weight teacher writes KB v1 and the training messages (ADR-0002, ADR-0005). The
teacher is an OpenAI-compatible chat endpoint, the same kind `inference.chat.ChatModel` already
calls with retries, key handling and diagnostics. But:
- ARCHITECTURE puts synthetic generation in `data`, and an import-linter contract says `data`
  "never runs models": it can't import `inference`.
- `ChatModel` is triage-specific: it builds the triage prompt and parses `TriageOutput`.
- `training` imports `data` and must never reach `inference`, even indirectly (ADR-0005).

## Options considered
1. A second HTTP client in `data`. This duplicates retries, key redaction and the redirect
   policy, the code most likely to leak a key.
2. Generation in `evaluation`, which may import everything. That gets the package's job wrong,
   and evaluation must stay free of anything that produces training data.
3. Extract a generic `ChatClient` into `inference/client.py`. `ChatModel` keeps triage on top of
   it, and a new `data.generation` subpackage may import `triagelm.inference.client` (the client,
   `ChatMessage` and `Completion`), and nothing else may.
4. A protocol in `schemas`, with the wiring in a new top-level entry package. That needs a new
   top-level package, which CLAUDE.md requires asking for.

## Decision
Option 3.
- **Client (T2.1a).** `inference.client.ChatClient.complete(messages) -> Completion` holds the
  transport, key handling, retries, backoff and the envelope.
  - `ChatMessage` (the client's input) moves from `inference.prompt` into `inference.client`, so
    the client depends on no triage module.
  - `Completion` carries the text, any split reasoning, the latency and `CallDiagnostics` (finish
    reason, refusal, usage, attempts, wall time).
  - `EndpointConfig` holds the endpoint fields. `ChatModelConfig` adds the triage `route`, and
    the teacher config (T2.1c) adds what ADR-0002 needs.
- **Contract (T2.1c, with the first generation module).** The "data never runs models" contract
  gains one exception through `ignore_imports`: `triagelm.data.generation.**` may import
  `triagelm.inference.client`, and only that module.
  - An ignored edge leaves the contract's graph, so on its own it would let another `data` module
    reach models indirectly by importing `data.generation`. T2.1c therefore adds a second
    contract: no other `data` module imports `triagelm.data.generation`.
- **Training.** The existing contract that training never reaches `inference`, even indirectly,
  already keeps training from importing `data.generation`. Training consumes generated data only
  as files, read back through `TrainingExample`.
- **Licensing.** Generation takes a teacher config that refuses frontier hosts and models, and
  records the model id and licence in the MANIFEST (ADR-0002).

## Consequences
- One HTTP client for every model call: the security fixes made in T1.3b (redaction before
  truncation, no redirects, https for keys) cover the teacher too.
- `ChatMessage` and `Completion` live in `inference.client`, not `schemas`: they are the
  transport's input and output, not domain contracts. Generation prompts are plain chat messages,
  and what a model writes enters the project only as validated `schemas` types (`EvalRecord`,
  `PolicySnippet`), which keeps the CLAUDE.md rule that model inputs and outputs cross module
  boundaries as Pydantic contracts.
- ARCHITECTURE's import table is updated when the contract changes (T2.1c).
