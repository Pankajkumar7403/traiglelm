"""Typed config loading. All tunable values live in configs/*.yaml."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triagelm.schemas import Language, Route, decoding_json_schema

_Config = TypeVar("_Config", bound=BaseModel)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _load_yaml(path: Path, model: type[_Config]) -> _Config:
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return model.model_validate(raw)


class EvalGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    golden_set: Path
    min_json_validity: float = Field(ge=0.0, le=1.0)
    min_intent_macro_f1: float = Field(ge=0.0, le=1.0)
    min_tool_call_exact_match: float = Field(ge=0.0, le=1.0)
    max_leakage_jaccard: float = Field(ge=0.0, le=1.0)


def load_eval_gate(path: Path) -> EvalGateConfig:
    return _load_yaml(path, EvalGateConfig)


class EvalConfig(BaseModel):
    """Eval harness settings (configs/eval.yaml)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_resamples: int = Field(ge=1)
    confidence: float = Field(gt=0.0, lt=1.0)
    seed: int
    retrieval_k: int = Field(ge=1)
    kb_dir: Path
    reports_dir: Path


def load_eval_config(path: Path) -> EvalConfig:
    return _load_yaml(path, EvalConfig)


# Max CMI between two languages is 50 (an even split), so a bucket edge above it is unreachable.
_MAX_CMI = 50.0


class SliceConfig(BaseModel):
    """Code-mix slicing (configs/slices.yaml, T1.4a): bucket edge and romanised-Hindi lexicon."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    heavy_from: float = Field(gt=0.0, le=_MAX_CMI)
    lexicon: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct_lowercase_words(self) -> Self:
        bad = [
            w
            for w in self.lexicon
            if len(w) < 2 or not (w.isascii() and w.isalpha()) or w != w.lower()
        ]
        if bad:
            raise ValueError(f"lexicon entries must be lowercase Roman words of 2+ letters: {bad}")
        if len(set(self.lexicon)) != len(self.lexicon):
            raise ValueError("lexicon has duplicate entries")
        return self


def load_slice_config(path: Path) -> SliceConfig:
    return _load_yaml(path, SliceConfig)


class DecodingSettings(BaseModel):
    """How a chat model decodes (T1.3b). Runs record these next to their metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = Field(ge=0.0, le=2.0)
    # Required when sampling, so the server's generation_config never fills it in unrecorded.
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int = Field(ge=1)
    seed: int | None = None
    stop: tuple[str, ...] = ()
    # `json_schema` is sent without `strict`: vLLM enforces it as a grammar, other providers may
    # not, so compare systems in `text` mode or report each provider's enforcement (T1.3d).
    response_format: Literal["text", "json_object", "json_schema"] = "text"
    # None sends nothing; True/False is sent as `chat_template_kwargs` (vLLM, Qwen3 thinking).
    enable_thinking: bool | None = None
    # None sends nothing, leaving the provider's default (high for the Cerebras teacher). Reasoning
    # tokens count towards max_tokens.
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def _sampling_is_pinned(self) -> Self:
        if self.temperature > 0.0 and self.top_p is None:
            raise ValueError("set top_p when temperature > 0, so sampling is fully recorded")
        return self


class EndpointConfig(BaseModel):
    """An OpenAI-compatible chat endpoint (ADR-0010). Names the key's env var only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str
    model: str = Field(min_length=1)
    # The weights revision the server was launched with (recorded, not sent); pin it for T1.3d.
    revision: str | None = None
    api_key_env: str | None = None
    decoding: DecodingSettings
    timeout_s: float = Field(gt=0.0)
    max_retries: int = Field(ge=0, le=10)
    backoff_s: float = Field(ge=0.0)
    max_backoff_s: float = Field(gt=0.0)  # cap on any wait, including a server's Retry-After

    @model_validator(mode="after")
    def _safe_base_url(self) -> Self:
        url = urlsplit(self.base_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("base_url must be an http(s) URL with a host")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("base_url must not carry credentials, a query or a fragment")
        if self.api_key_env and url.scheme != "https" and url.hostname not in _LOOPBACK_HOSTS:
            raise ValueError("an API key is only sent over https (or to a loopback host)")
        return self


class ChatModelConfig(EndpointConfig):
    """A triage system's endpoint (configs/models/*.yaml): the endpoint plus its route."""

    route: Route


# ADR-0002/0011: every teacher is listed here after its weights' licence was read. Exact matches
# only: name patterns let closed tiers and frontier-distilled models through.
APPROVED_TEACHERS = frozenset(
    {("qwen-3.8-27b", "Qwen/Qwen3.8-27B", "apache-2.0", "api.cerebras.ai")}
)


class TeacherConfig(EndpointConfig):
    """The synthetic-data teacher (configs/teacher.yaml): an open-weight model and its licence."""

    weights: str = Field(min_length=1)  # the public repo of the weights being served
    licence: Literal["apache-2.0", "mit"]
    licence_url: str = Field(pattern=r"^https://")
    max_drafts: int = Field(ge=1, le=5)

    @model_validator(mode="after")
    def _approved(self) -> Self:
        host = urlsplit(self.base_url).hostname or ""
        if (self.model, self.weights, self.licence, host) not in APPROVED_TEACHERS:
            raise ValueError(
                f"{self.model!r} ({self.weights}, {self.licence}) at {host} is not an approved "
                "teacher (ADR-0011)"
            )
        return self


def load_teacher_config(path: Path) -> TeacherConfig:
    return _load_yaml(path, TeacherConfig)


class ScenarioConfig(BaseModel):
    """How many situations the teacher proposes and keeps per job (configs/scenarios.yaml)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposals: int = Field(ge=1, le=20)
    keep: int = Field(ge=1, le=99)
    max_similarity: float = Field(ge=0.0, le=1.0)


def load_scenario_config(path: Path) -> ScenarioConfig:
    return _load_yaml(path, ScenarioConfig)


Tone = Literal["calm", "polite", "annoyed", "worried", "confused", "rushed"]
Length = Literal["very_short", "short", "medium"]
Typos = Literal["none", "few", "many"]
_Weight = Annotated[int, Field(ge=1)]


class MessagePlanConfig(BaseModel):
    """How generated training messages vary (configs/message_plan.yaml, T2.1d)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    year: int = Field(ge=2000, le=2100)
    optional_slot_rate: float = Field(ge=0.0, le=1.0)
    languages: dict[Language, _Weight] = Field(min_length=1)
    tones: dict[Tone, _Weight] = Field(min_length=1)
    lengths: dict[Length, _Weight] = Field(min_length=1)
    typos: dict[Typos, _Weight] = Field(min_length=1)


def load_message_plan_config(path: Path) -> MessagePlanConfig:
    return _load_yaml(path, MessagePlanConfig)


class MessageConfig(BaseModel):
    """How many training messages the teacher writes (configs/messages.yaml, T2.1d3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int = Field(ge=1)
    batch_size: int = Field(ge=1, le=20)


def load_message_config(path: Path) -> MessageConfig:
    return _load_yaml(path, MessageConfig)


class DatasetConfig(BaseModel):
    """How generated messages become train and dev (configs/dataset.yaml, ADR-0014)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9_]+$")  # a folder under data/processed/
    seed: int
    dev_share: float = Field(gt=0.0, lt=0.5)
    max_similarity: float = Field(gt=0.0, le=1.0)


def load_dataset_config(path: Path) -> DatasetConfig:
    return _load_yaml(path, DatasetConfig)


class FewShotConfig(BaseModel):
    """Where the few-shot examples come from (configs/few_shot.yaml, T2.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    train: Path
    train_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int


def load_few_shot_config(path: Path) -> FewShotConfig:
    return _load_yaml(path, FewShotConfig)


class RunSettings(BaseModel):
    """A key-free view of a chat system's settings, for a run's metadata (T1.3c)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    revision: str | None
    base_url: str
    route: Route
    decoding: DecodingSettings
    response_schema_sha256: str | None  # set when the schema is sent as `response_format`

    @classmethod
    def of(cls, config: ChatModelConfig) -> RunSettings:
        schema_sha = None
        if config.decoding.response_format == "json_schema":
            schema = json.dumps(decoding_json_schema(), sort_keys=True)
            schema_sha = hashlib.sha256(schema.encode("utf-8")).hexdigest()
        return cls(
            model=config.model,
            revision=config.revision,
            base_url=config.base_url.rstrip("/"),
            route=config.route,
            decoding=config.decoding,
            response_schema_sha256=schema_sha,
        )


def load_chat_model_config(path: Path) -> ChatModelConfig:
    return _load_yaml(path, ChatModelConfig)
