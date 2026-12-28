"""The kept scenario set as committed (ADR-0012).

Failures name job ids and label values only, so nobody has to read a situation to act on one.
"""

import hashlib
from collections import Counter
from functools import cache
from pathlib import Path
from typing import get_args
from urllib.parse import urlsplit

from triagelm.config import APPROVED_TEACHERS, load_scenario_config
from triagelm.data.generation.scenario_prompts import JOBS
from triagelm.data.generation.scenario_writer import ScenarioSet, load_scenario_set
from triagelm.data.scenarios import load_human_scenarios
from triagelm.schemas import EscalationReason, Intent

ROOT = Path(__file__).resolve().parents[2]
# Every proposal of this job was refused by the blind label. A job is never rerun alone,
# so the human wrote these situations instead.
KEPT_NOTHING = {"other"}
# The human's file as agreed: any change to a text or label must be theirs, and shows up here.
# The hash is over the loaded records, so a new `Scenario` field changes it too.
HUMAN_SHA256 = "e78fdf0b37bedf205cde907e28cff053a6d7cf9a378e022f12f1d50031419eab"


@cache
def _set() -> ScenarioSet:
    # Loading checks every job's scenarios against its recorded hash and the label rules.
    return load_scenario_set(ROOT / "data" / "scenarios.json")


def test_every_job_has_a_record_and_all_but_the_known_gap_are_full() -> None:
    keep = load_scenario_config(ROOT / "configs" / "scenarios.yaml").keep
    counts = {job: len(record.scenarios) for job, record in _set().jobs.items()}

    assert counts == {job.id: 0 if job.id in KEPT_NOTHING else keep for job in JOBS}


def test_every_other_intent_and_every_reason_is_covered() -> None:
    scenarios = _set().scenarios()
    missing = set(Intent) - {s.intent for s in scenarios}
    reasons = Counter(s.reason for s in scenarios if s.reason)

    assert missing == {Intent.OTHER}
    assert set(reasons) == set(get_args(EscalationReason))


def test_scenario_ids_are_unique() -> None:
    ids = [s.id for s in _set().scenarios()]
    assert len(ids) == len(set(ids))


def test_one_approved_teacher_and_one_recipe_made_the_set_from_clean_code() -> None:
    records = _set().jobs.values()
    used = {(r.model, r.weights, r.licence, urlsplit(r.base_url).hostname) for r in records}

    assert used <= APPROVED_TEACHERS
    assert len({r.recipe_sha256 for r in records}) == 1
    assert not any(r.git_dirty for r in records)


def test_the_human_situations_fill_the_gap() -> None:
    human = load_human_scenarios(ROOT / "data" / "scenarios_human.json")
    scenarios = (*_set().scenarios(), *human)

    dumped = "\n".join(s.model_dump_json() for s in human)
    assert hashlib.sha256(dumped.encode()).hexdigest() == HUMAN_SHA256
    assert {s.intent.value for s in human} == KEPT_NOTHING
    assert {s.intent for s in scenarios} == set(Intent)
    assert len({s.id for s in scenarios}) == len(scenarios)
