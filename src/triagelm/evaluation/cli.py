"""`python -m triagelm.evaluation.cli`: evaluate one configured chat system on a dataset (T1.3c2).

Run from the repo root. Zero-shot unless `--few-shots` names a config (T2.4), and without retrieval
until T4.1. If a run stops (an outage, a spent rate limit), rerun the same command:
finished items are checkpointed and are not called again.
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import yaml
from pydantic import ValidationError

from triagelm.config import load_chat_model_config, load_eval_config, load_few_shot_config
from triagelm.data.few_shot import load_few_shots
from triagelm.data.test_set import DatasetError
from triagelm.evaluation.checkpoint import CheckpointError
from triagelm.evaluation.harness import HarnessError, code_version, prompted_system, run_eval
from triagelm.evaluation.report import Environment, RunOrigin
from triagelm.inference.chat import ChatModel
from triagelm.inference.client import ChatClientError
from triagelm.inference.http import Transport, urllib_transport

# Packages whose versions can change results; recorded with every run.
RECORDED_PACKAGES = ("pydantic", "pyyaml", "triagelm")
DEFAULT_EVAL_CONFIG = Path("configs/eval.yaml")


def environment(
    server_info: str | None, packages: Sequence[str] = RECORDED_PACKAGES
) -> Environment:
    return Environment(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={name: _version(name) for name in packages},
        server_info=server_info,
    )


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _resume_hint(origin: RunOrigin) -> str:
    if origin.code.dirty:
        return "nothing was checkpointed (uncommitted changes): commit, then rerun"
    return "finished items are checkpointed: rerun the same command to resume"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m triagelm.evaluation.cli", description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="configs/models/<name>.yaml")
    parser.add_argument("--dataset", type=Path, required=True, help="an EvalRecord JSONL file")
    parser.add_argument("--system", required=True, help="run name, e.g. qwen3-1.7b-zero-shot")
    parser.add_argument("--config", type=Path, default=DEFAULT_EVAL_CONFIG)
    parser.add_argument("--few-shots", type=Path, help="configs/few_shot.yaml; default zero-shot")
    parser.add_argument(
        "--server-info", help="what the client can't see: server version, launch flags, GPU"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Transport = urllib_transport,
    env: Mapping[str, str] = os.environ,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    repo: Path = Path(),
) -> Path:
    """Run the evaluation and return the run directory; any failure exits 1 with one line."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:  # setup: nothing has been called yet
        config = load_eval_config(args.config)
        shots = load_few_shots(load_few_shot_config(args.few_shots)) if args.few_shots else ()
        model = ChatModel(
            load_chat_model_config(args.model), transport=transport, env=env, few_shots=shots
        )
        origin = RunOrigin(
            code=code_version(repo), started_at=now(), environment=environment(args.server_info)
        )
        system = prompted_system(args.system, model)
    except (
        OSError,
        yaml.YAMLError,
        ValidationError,
        HarnessError,
        DatasetError,
        ChatClientError,
    ) as err:
        raise SystemExit(f"error: {' '.join(str(err).split())}") from None
    try:
        return run_eval(model, system=system, dataset=args.dataset, config=config, origin=origin)
    except ChatClientError as err:
        raise SystemExit(f"error: {err}; {_resume_hint(origin)}") from None
    except (OSError, HarnessError, DatasetError, CheckpointError) as err:
        raise SystemExit(f"error: {err}") from None


if __name__ == "__main__":
    main()
