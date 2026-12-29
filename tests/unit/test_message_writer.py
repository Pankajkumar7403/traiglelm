"""Message writer against a fake teacher (T2.1d3)."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import pytest

from tests.chat_fakes import ScriptedTransport, chat_completion
from tests.fakes import make_git_repo
from triagelm.data.call_records import ManifestError
from triagelm.data.generation import message_writer
from triagelm.data.generation.message_prompts import CHECK_PROMPT, LABEL_PROMPT, WRITE_PROMPT
from triagelm.data.generation.message_writer import main
from triagelm.data.messages import load_message_set
from triagelm.inference.http import HttpResponse
from triagelm.schemas import URGENCY_RULES, EscalationReason, Intent

ROOT = Path(__file__).resolve().parents[2]
USAGE = {"usage": {"prompt_tokens": 100, "completion_tokens": 40}, "model": "served-qwen"}
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "refund_status-00",
        "intent": "refund_status",
        "situation": "Secret refund situation",
        "urgency": "medium",
        "tool": "get_refund_status",
        "needs": ["order_id"],
    },
    {
        "id": "other-00",
        "intent": "other",
        "situation": "Secret off topic situation",
        "urgency": "low",
        "tool": "none",
    },
]
LEGAL: dict[str, Any] = {
    "id": "complaint-00",
    "intent": "complaint",
    "situation": "Secret legal situation",
    "urgency": "high",
    "tool": "escalate_to_human",
    "reason": "legal",
    "payment_method": "card",
    "needs": ["product_name"],
    "products": ["lamp"],
}
DOC = """---
id: refund-timelines
title: Refund timelines
intents: [refund_status]
effective_date: 2026-01-01
provenance: {provenance}
---
Refunds take 5 to 7 working days.
"""
REFUND_REPLY = "We are checking it. Refunds take 5 to 7 working days."
PLAIN_REPLY = "We can help with orders, payments and mobile service."
PLAN = """seed: 1
year: 2026
optional_slot_rate: 0.5
languages: {en: 1}
tones: {calm: 1}
lengths: {short: 1}
typos: {none: 1}
"""


class Run:
    def __init__(self, tmp_path: Path, count: int = 2, batch_size: int = 2) -> None:
        self.dir = tmp_path
        self.out = tmp_path / "out" / "messages.json"
        self.repo = make_git_repo(tmp_path / "repo")
        self.scenarios(*SCENARIOS)
        self.settings(count, batch_size)
        self.doc("open_weight")
        (tmp_path / "plan.yaml").write_text(PLAN, encoding="utf-8")

    def scenarios(self, *raw: dict[str, Any]) -> None:
        (self.dir / "human.json").write_text(json.dumps(raw), encoding="utf-8")

    def settings(self, count: int, batch_size: int) -> None:
        text = f"count: {count}\nbatch_size: {batch_size}\n"
        (self.dir / "messages.yaml").write_text(text, encoding="utf-8")

    def doc(self, provenance: str) -> None:
        folder = self.dir / "kb" / "orders"
        folder.mkdir(parents=True, exist_ok=True)
        text = DOC.format(provenance=provenance)
        (folder / "refund-timelines.md").write_text(text, encoding="utf-8")

    def __call__(self, transport: ScriptedTransport, *extra: str) -> int:
        argv = ["--config", str(ROOT / "configs" / "teacher.yaml"), "--out", str(self.out)]
        argv += ["--settings", str(self.dir / "messages.yaml")]
        argv += ["--plan", str(self.dir / "plan.yaml"), "--human", str(self.dir / "human.json")]
        argv += ["--scenarios", str(self.dir / "none.json"), "--kb", str(self.dir / "kb")]
        env = {"CEREBRAS_API_KEY": "secret-key"}
        return main([*argv, *extra], transport=transport, env=env, repo=self.repo)

    def included(self) -> dict[str, str]:
        """The identifiers the plan drew for the refund, read from what a trial would be sent."""
        probe = Teacher(HttpResponse(401, b"{}"))
        with pytest.raises(SystemExit):
            self(probe, "--trial", "1")
        include: dict[str, str] = _items(probe, 0)[0]["include"]
        return include


def _items(transport: ScriptedTransport, call: int) -> list[dict[str, Any]]:
    """The numbered items the teacher was sent."""
    text = transport.calls[call][2]["messages"][-1]["content"]
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"n"')]


Answers = dict[str, dict[str, Any]]
EMPTY = chat_completion("", top=USAGE)


class Teacher(ScriptedTransport):
    """Answers each numbered item by its situation or message, wherever it is in the list."""

    def __init__(self, *replies: HttpResponse | Answers) -> None:
        super().__init__()
        self.script = list(replies)

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse:
        reply = self.script.pop(0)
        self.replies = [reply if isinstance(reply, HttpResponse) else EMPTY]
        answer = super().__call__(url, headers, body, timeout_s)
        if isinstance(reply, HttpResponse):
            return answer
        items = [
            {"n": item["n"]} | reply[key]
            for item in _items(self, -1)
            if (key := item.get("situation") or item["message"]) in reply
        ]
        return chat_completion(json.dumps({"items": items}), top=USAGE)


def _label(**change: Any) -> dict[str, Any]:
    base = {"intent": "refund_status", "urgency": "medium", "language": "en"}
    rest: dict[str, Any] = {
        "tool": "get_refund_status",
        "reason": None,
        "payment_method": None,
        "entities": {},
    }
    return base | rest | change


REFUND_AT, OTHER_AT = (s["situation"] for s in SCENARIOS)
OTHER_LABEL = _label(intent="other", urgency="low", tool="none")
OTHER = {"message": "Who will win the match tonight?", "reply": PLAIN_REPLY}
OTHER_TEXT = OTHER["message"]
OK: dict[str, Any] = {"problems": []}


class Good:
    """Good answers for the two default specs."""

    def __init__(self, run: Run) -> None:
        self.order = run.included()["order_id"]
        self.text = f"When is my refund for {self.order}?"
        self.refund = {"message": self.text, "reply": REFUND_REPLY}
        self.label = _label(entities={"order_id": self.order.lstrip("#"), "amount": None})
        self.written: Answers = {REFUND_AT: self.refund, OTHER_AT: OTHER}
        self.labels: Answers = {self.text: self.label, OTHER_TEXT: OTHER_LABEL}
        self.checks: Answers = {self.text: OK, OTHER_TEXT: OK}

    def all(self) -> list[HttpResponse | Answers]:
        return [self.written, self.labels, self.checks]


def _by_id(run: Run) -> dict[str, Any]:
    return {m.group_id: m for m in load_message_set(run.out).messages()}


def test_accepted_messages_are_kept_with_label_group_and_docs(tmp_path: Path) -> None:
    run = Run(tmp_path)
    good = Good(run)

    assert run(Teacher(*good.all())) == 0

    record = load_message_set(run.out).batches["batch-0000"]
    kept = _by_id(run)
    refund, other = kept["refund_status-00"], kept["other-00"]
    assert refund.message.text == good.refund["message"]
    assert refund.label.model_dump(mode="json") == {
        "intent": "refund_status",
        "entities": {"order_id": good.order.lstrip("#")},
        "urgency": "medium",
        "language": "en",
        "tool_call": {
            "name": "get_refund_status",
            "args": {"order_id": good.order.lstrip("#")},
        },
        "reply": REFUND_REPLY,
    }
    assert (refund.message.id, refund.group_id) == ("gen-00000", "refund_status-00")
    assert (refund.doc_ids, other.doc_ids) == (("refund-timelines",), ())
    assert (record.drafts, record.prompt_tokens, record.missing) == (1, 300, ())
    assert "secret-key" not in run.out.read_text(encoding="utf-8")


def test_the_labeller_sees_only_messages_and_the_checker_sees_no_label(tmp_path: Path) -> None:
    run = Run(tmp_path)
    good = Good(run)
    transport = Teacher(*good.all())
    run(transport)

    policies = {i["situation"]: i["policies"] for i in _items(transport, 0)}
    assert policies == {REFUND_AT: ["refund-timelines"], OTHER_AT: []}
    assert "Refunds take 5 to 7" in transport.calls[0][2]["messages"][-1]["content"]
    seen = _items(transport, 1)
    assert [set(i) for i in seen] == [{"n", "message"}] * 2
    assert {i["message"] for i in seen} == {good.text, OTHER_TEXT}
    assert [set(i) for i in _items(transport, 2)] == [
        {"n", "message", "reply", "action", "policies"}
    ] * 2


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"intent": "order_status"}, "intent"),
        ({"urgency": "high"}, "urgency"),
        ({"language": "hinglish"}, "language"),
        ({"tool": "none"}, "tool"),
        ({"reason": "legal"}, "reason"),
        ({"payment_method": "upi"}, "payment_method"),
        ({"entities": {}}, "order_id"),
        ({"entities": {"colour": "red"}}, "unknown entity"),
        ({"n": 9}, "no usable label"),
        ({"entities": None}, "no usable label"),
    ],
)
def test_a_message_read_differently_is_written_again(
    tmp_path: Path, change: dict[str, Any], named: str, caplog: pytest.LogCaptureFixture
) -> None:
    run = Run(tmp_path)
    good = Good(run)
    changed = good.labels | {good.text: good.label | change}
    transport = Teacher(good.written, changed, good.checks, *good.all())

    assert run(transport) == 0

    (again,) = _items(transport, 3)
    assert named in again["fix"][0]
    assert again["your_last_try"] == good.refund
    record = load_message_set(run.out).batches["batch-0000"]
    assert len(record.messages) == 2
    assert record.drafts == 2
    assert [k.split(":")[0] for k in record.rejected] == ["refund_status"]
    assert "colour" not in run.out.read_text(encoding="utf-8")


def test_a_bad_reply_is_written_again_and_its_problem_is_not_recorded(tmp_path: Path) -> None:
    run = Run(tmp_path)
    good = Good(run)
    only_one: Answers = {good.text: {"problems": ["promises free socks"]}}
    transport = Teacher(good.written, good.labels, only_one, *good.all())

    assert run(transport) == 0

    fixes = {i["situation"]: i["fix"] for i in _items(transport, 3)}
    assert fixes[REFUND_AT] == ["reply: promises free socks"]
    assert "could not be checked" in fixes[OTHER_AT][0]
    assert "socks" not in run.out.read_text(encoding="utf-8")
    assert load_message_set(run.out).batches["batch-0000"].rejected == {
        "other: reply: it could not be checked; write it plainly": 1,
        "refund_status: reply: the teacher found problems": 1,
    }


def test_drafts_that_fail_the_code_checks_never_reach_the_labeller(tmp_path: Path) -> None:
    run = Run(tmp_path)
    good = Good(run)
    bad = {"message": "When is my refund coming then?", "reply": "It takes 99 days."}
    transport = Teacher({REFUND_AT: bad}, *good.all())

    assert run(transport) == 0

    asked = {i["situation"]: i for i in _items(transport, 1)}
    assert [p.split(":")[0] for p in asked[REFUND_AT]["fix"]] == ["message", "reply"]
    assert asked[OTHER_AT]["fix"] == ["no usable item with this number"]
    assert "your_last_try" not in asked[OTHER_AT]


def test_a_reply_too_long_for_the_label_is_refused_and_not_a_crash(tmp_path: Path) -> None:
    run = Run(tmp_path)
    good = Good(run)
    long = good.refund | {"reply": f"{good.order} " * 200}
    transport = Teacher(good.written | {REFUND_AT: long}, good.labels, good.checks, *good.all())

    assert run(transport) == 0
    assert "characters" in _items(transport, 3)[0]["fix"][0]


def test_a_message_may_not_repeat_one_of_this_or_an_earlier_batch(tmp_path: Path) -> None:
    text = "Do penguins have knees or not?"
    different = {OTHER_AT: OTHER | {"message": text}}
    labels, checks = {OTHER_TEXT: OTHER_LABEL, text: OTHER_LABEL}, {OTHER_TEXT: OK, text: OK}
    repeat = {OTHER_AT: OTHER | {"message": OTHER_TEXT.upper()}}

    run = Run(tmp_path / "one", count=2, batch_size=1)
    run.scenarios(SCENARIOS[1])
    transport = Teacher({OTHER_AT: OTHER}, labels, checks, repeat, different, labels, checks)
    assert run(transport) == 0
    assert _items(transport, 4)[0]["fix"] == ["message: repeats another one"]

    both = Run(tmp_path / "two", count=2, batch_size=2)
    both.scenarios(SCENARIOS[1])
    transport = Teacher({OTHER_AT: OTHER}, labels, checks, different, labels, checks)
    assert both(transport) == 0
    assert len(_items(transport, 3)) == 1


def test_a_message_that_never_passes_is_missing_and_the_gap_is_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = Run(tmp_path)
    good = Good(run)
    transport = Teacher({REFUND_AT: good.refund}, good.labels, good.checks, *[EMPTY] * 3)

    assert run(transport) == 1

    record = load_message_set(run.out).batches["batch-0000"]
    assert record.missing == ("gen-00001",)
    assert record.rejected == {"other: no usable item with this number": 4}
    assert "no message was kept for: other" in caplog.text
    asks = [transport.calls[i][2]["messages"][-1]["content"] for i in range(3, 6)]
    assert len(set(asks)) == 3  # the seed is fixed: an equal prompt would get an equal reply
    assert run(Teacher()) == 1  # recorded, so never run again


def test_a_batch_that_keeps_nothing_stops_the_spending(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = Run(tmp_path, batch_size=1)
    transport = Teacher(*[EMPTY] * 4)

    assert run(transport) == 1
    assert len(transport.calls) == 4
    assert "batch-0000 kept nothing" in caplog.text
    assert list(load_message_set(run.out).batches) == ["batch-0000"]


def test_neither_the_batches_nor_the_labeller_follow_the_plan_order(tmp_path: Path) -> None:
    names = [f"topic {chr(97 + i)}" for i in range(12)]
    run = Run(tmp_path, count=12, batch_size=12)
    run.scenarios(
        *(
            SCENARIOS[1] | {"id": f"other-{i}", "situation": f"Asks {n}"}
            for i, n in enumerate(names)
        )
    )
    texts = {f"Asks {n}": f"Tell me more on {n}" for n in names}
    transport = Teacher(
        {at: {"message": text, "reply": PLAIN_REPLY} for at, text in texts.items()},
        dict.fromkeys(texts.values(), OTHER_LABEL),
        dict.fromkeys(texts.values(), OK),
    )

    assert run(transport) == 0
    written = [texts[i["situation"]] for i in _items(transport, 0)]
    labelled = [i["message"] for i in _items(transport, 1)]
    assert sorted(written) == sorted(labelled) == sorted(texts.values())
    assert written != list(texts.values())
    assert labelled not in (written, list(texts.values()))


def test_an_escalation_with_product_and_instrument(tmp_path: Path) -> None:
    run = Run(tmp_path, count=1)
    run.scenarios(LEGAL)
    message = "My lawyer will act over the Lamp I bought by card"
    label = _label(
        intent="complaint",
        urgency="high",
        tool="escalate_to_human",
        reason="legal",
        payment_method="card",
        entities={"product_name": "Lamp", "payment_method": "card"},
    )
    transport = Teacher(
        {LEGAL["situation"]: {"message": message, "reply": "A human agent will take over."}},
        {message: label},
        {message: OK},
    )

    assert run(transport) == 0

    (item,) = _items(transport, 0)
    assert (item["instrument"], item["include"]) == ("card", {"product_name": "lamp"})
    assert "escalation_reason" in item
    (kept,) = load_message_set(run.out).messages()
    assert kept.label.entities == {"product_name": "lamp", "payment_method": "card"}
    assert kept.label.tool_call.model_dump()["args"] == {"reason": "legal"}


def test_a_lost_reason_is_a_gap(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    run = Run(tmp_path, count=1)
    run.scenarios(LEGAL)
    assert run(Teacher(*[EMPTY] * 4)) == 1
    assert "complaint, reason legal" in caplog.text


def test_an_interrupted_run_continues_after_the_last_finished_batch(tmp_path: Path) -> None:
    run = Run(tmp_path, batch_size=1)
    good = Good(run)
    with pytest.raises(SystemExit, match="finished batches are kept"):
        run(Teacher(*good.all(), HttpResponse(401, b"{}")))
    assert len(load_message_set(run.out).messages()) == 1

    assert run(Teacher(*good.all())) == 0
    assert _by_id(run).keys() == {"refund_status-00", "other-00"}


@pytest.mark.parametrize("change", ["scenario", "doc", "count", "prompt"])
def test_a_changed_input_stops_the_run_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    run = Run(tmp_path)
    run(Teacher(*Good(run).all()))
    if change == "scenario":
        run.scenarios(SCENARIOS[0], SCENARIOS[1] | {"situation": "Another situation"})
    elif change == "doc":
        run.doc("human")
    elif change == "count":
        run.settings(3, 2)
    else:
        monkeypatch.setattr(message_writer, "CHECK_PROMPT", "x")

    with pytest.raises(SystemExit, match="whole set again"):
        run(Teacher())


def test_frontier_written_policies_are_refused(tmp_path: Path) -> None:
    run = Run(tmp_path)
    run.doc("frontier_draft")
    with pytest.raises(SystemExit, match="not trainable"):
        run(Teacher())


def test_an_edited_file_is_refused(tmp_path: Path) -> None:
    run = Run(tmp_path)
    run(Teacher(*Good(run).all()))
    text = run.out.read_text(encoding="utf-8")
    run.out.write_text(text.replace("match tonight", "game tonight"), encoding="utf-8")

    with pytest.raises(ManifestError, match=r"\['batch-0000'\] do not match"):
        load_message_set(run.out)


def test_a_trial_plans_only_the_intents_and_count_it_names(tmp_path: Path) -> None:
    run = Run(tmp_path, count=50)
    transport = Teacher({OTHER_AT: OTHER}, {OTHER_TEXT: OTHER_LABEL}, {OTHER_TEXT: OK})
    assert run(transport, "--trial", "1", "--intents", "other") == 0
    assert len(load_message_set(run.out).messages()) == 1


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--trial", "5"], "needs its own --out"),
        (["--trial", "0"], "at least 1"),
        (["--intents", "other"], "give --trial too"),
    ],
)
def test_unsafe_arguments_are_refused(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(argv, transport=Teacher(), env={})
    assert message in capsys.readouterr().err


def test_the_real_inputs_plan_every_intent_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    args = message_writer._parse_args(["--out", str(tmp_path / "out.json")])
    run = message_writer._prepare(args, ROOT)
    planned = [spec.scenario for batch in run.batches.values() for spec in batch]

    assert {s.intent for s in planned} == set(Intent)
    assert {s.reason for s in planned} == {None, *get_args(EscalationReason)}
    assert set(Intent) - run.policies.keys() == {Intent.OTHER}


def test_prompts_hold_the_rules_but_no_taxonomy_example_message() -> None:
    taxonomy = (ROOT / "docs" / "TAXONOMY.md").read_text(encoding="utf-8")
    rules_and_intents = taxonomy.split("## Escalation reasons")[0]
    examples = [e for e in re.findall(r'"([^"\n]+)"', rules_and_intents) if len(e.split()) > 2]
    for prompt in (WRITE_PROMPT, LABEL_PROMPT, CHECK_PROMPT):
        assert [e for e in examples if e.lower() in prompt.lower()] == []
    for prompt in (WRITE_PROMPT, LABEL_PROMPT):
        assert [rule for rule in URGENCY_RULES if rule not in prompt] == []
