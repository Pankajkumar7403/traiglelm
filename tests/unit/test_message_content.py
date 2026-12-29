"""The kept message set as committed (T2.1d4).

Failures name message ids, intents and kinds of problem only, so nobody has to read a message to
act on one (ADR-0011).
"""

from collections import Counter
from functools import cache
from pathlib import Path
from typing import get_args

from tests.teacher_records import assert_one_approved_teacher_and_clean_recipe
from triagelm.config import load_message_config, load_message_plan_config
from triagelm.data.generation.message_writer import MessageSet, load_message_set
from triagelm.data.generation.scenario_writer import load_scenario_set
from triagelm.data.message_checks import message_problems, reply_problems
from triagelm.data.message_plan import MessageSpec, plan_messages
from triagelm.data.scenarios import load_human_scenarios
from triagelm.data.text import normalise_text
from triagelm.retrieval.kb import load_kb_docs
from triagelm.schemas import EscalationReason, Intent, Language

ROOT = Path(__file__).resolve().parents[2]
# Fewest kept for one intent (`damaged_item`: the blind label kept reading another urgency).
FEWEST = 6


@cache
def _set() -> MessageSet:
    # Loading checks every batch's messages against its recorded hash.
    return load_message_set(ROOT / "data" / "messages.json")


@cache
def _plan() -> dict[str, MessageSpec]:
    data, configs = ROOT / "data", ROOT / "configs"
    human = load_human_scenarios(data / "scenarios_human.json")
    scenarios = (*load_scenario_set(data / "scenarios.json").scenarios(), *human)
    count = load_message_config(configs / "messages.yaml").count
    plan = load_message_plan_config(configs / "message_plan.yaml")
    return {spec.id: spec for spec in plan_messages(scenarios, count, plan)}


def test_every_planned_message_is_kept_or_recorded_as_missing_once() -> None:
    kept = [m.message.id for m in _set().messages()]
    missing = [i for record in _set().batches.values() for i in record.missing]

    assert sorted([*kept, *missing]) == sorted(_plan())
    assert (len(kept), len(missing)) == (566, 94)


def test_every_intent_language_and_reason_is_covered() -> None:
    messages = _set().messages()
    counts = Counter(m.label.intent for m in messages)
    reasons = {_plan()[m.message.id].scenario.reason for m in messages}

    assert set(counts) == set(Intent)
    assert min(counts.values()) >= FEWEST
    assert {m.label.language for m in messages} == set(Language)
    assert reasons - {None} == set(get_args(EscalationReason))


def test_labels_and_groups_are_the_planned_ones() -> None:
    wrong = []
    for made in _set().messages():
        spec, label = _plan()[made.message.id], made.label
        planned = (spec.group_id, spec.scenario.intent, spec.scenario.urgency, spec.language)
        if (
            (made.group_id, label.intent, label.urgency, label.language) != planned
            or label.entities != spec.entities
            or label.tool_call != spec.tool_call()
        ):
            wrong.append(spec.id)

    assert not wrong


def test_every_message_and_reply_still_passes_the_checks_in_code() -> None:
    docs = load_kb_docs(ROOT / "data" / "kb_v1")
    found = {}
    for made in _set().messages():
        spec, text = _plan()[made.message.id], made.message.text
        about = [doc for doc in docs if spec.scenario.intent in doc.intents]
        policies = [f"{doc.title}\n\n{doc.body}" for doc in about]
        problems = message_problems(spec, text)
        problems += reply_problems(spec, text, made.label.reply, policies)
        if made.doc_ids != tuple(doc.id for doc in about):
            problems.append("doc_ids are not the intent's KB docs")
        if problems:
            found[spec.id] = problems

    assert not found


def test_no_message_repeats_another() -> None:
    counts = Counter(normalise_text(m.message.text) for m in _set().messages())
    assert sum(n - 1 for n in counts.values()) == 0


def test_one_approved_teacher_and_one_recipe_made_the_set_from_clean_code() -> None:
    records = _set().batches.values()

    assert_one_approved_teacher_and_clean_recipe(records)
    assert len({r.git_sha for r in records}) == 1
