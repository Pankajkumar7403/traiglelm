# Architecture

## Data flow
```
message ─► retrieval.search(policy KB) ─► inference.ChatModel.triage(msg, snippets)  [student endpoint]
                                              │ TriagePrediction (output + confidence)
                                              ▼
                                   routing.Cascade ──low conf / invalid──► inference.ChatModel  [frontier endpoint]
                                              │
                                              ▼
                                   serving (FastAPI) ─► logs (latency, route, validity)

offline:  data (generate → filter → dedupe → split) ─► training (QLoRA SFT) ─► model artifact
          evaluation (harness, metrics, judge) runs any TriageModel on a dataset
```

## Packages (src/triagelm/) and what each may import
| Package | Responsibility | May import |
|---|---|---|
| `schemas/` | Pydantic contracts, `TrainingExample` gate, `TriageModel`/`Retriever` protocols | nothing internal |
| `config.py` | Load `configs/*.yaml` into typed settings | `schemas` |
| `data/` | Synthetic generation, filtering, dedupe, splits, leakage checks | `schemas`, `config`, `retrieval` (KB via `retrieval.kb`); only `data.generation` may also import `inference.client` (ADR-0010) |
| `retrieval/` | BM25 + embedding + hybrid search over policy KB | `schemas`, `config` |
| `inference/` | `ChatClient` (one HTTP client for every model call, ADR-0010) and `ChatModel` on top of it (any OpenAI-compatible endpoint: vLLM, llama.cpp server, frontier API; set by `configs/models/*.yaml`), prompt building, output parsing, constrained decoding | `schemas`, `config`, `retrieval` |
| `routing/` | Cascade: confidence scoring, thresholds, fallback | `schemas`, `config`, `inference` |
| `training/` | SFT/DPO jobs, dataset formatting, checkpoint export; takes `TrainingExample`s (rule, not enforced: ADR-0005) | `schemas`, `config`, `data` modules that never reach `retrieval`, even indirectly |
| `evaluation/` | Metrics, harness, LLM judge, calibration, bootstrap CIs, reports | everything except `training`, `serving` |
| `serving/` | FastAPI app, request logging | `schemas`, `config`, `routing`, `inference`, `retrieval` |

Enforced by import-linter (`make imports`). Key rules:
- `schemas` imports nothing from the project.
- The production path (`serving`, `routing`, `inference`, `retrieval`) never imports `training`, `evaluation` or `data`.
- `training` and `evaluation` don't import each other. Nothing imports `serving`.
- `config` imports only `schemas`. `data` may import `retrieval` but never models, except `data.generation` through `inference.client`.
- `training` never reaches `retrieval`, `inference` or `routing`, even indirectly (ADR-0005).
- `routing` doesn't import `retrieval` directly; it goes through `inference`.

## Key interfaces (stable; changing one needs an ADR)
Defined in `schemas/` (import from `triagelm.schemas`):
```python
class TriageModel(Protocol):
    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction: ...

class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[PolicySnippet]: ...
```
Every system (prompted base, student, frontier, cascade) implements `TriageModel`, so the eval
harness compares all of them with the same code.

## Artifacts and data locations
- `data/raw` → `data/interim` → `data/processed` (generated; gitignored; versioned via HF Hub).
- `data/eval/frozen/` holds the frozen test sets (`test_v0` is Claude-drafted, ADR-0006). Read-only;
  never used for training. `data/eval/candidates/` holds their drafts and annotation records.
- Eval runs: `reports/<run_id>/metrics.json` (`evaluation.report.RunReport`: metrics with CIs, run
  metadata incl. dataset hash, KB fingerprint and `SystemInfo`; invalid-output counts by reason
  and remote-call costs, ADR-0008) + `predictions.jsonl`; write-once, gitignored.
- Model checkpoints live on HF Hub, not in git. Experiment tracking: see ADR-0003.

## Cross-cutting
Config: YAML → Pydantic settings. Logging: stdlib `logging`, JSON in serving.
Randomness: explicit seeds. Errors: raise typed exceptions; never swallow them.
