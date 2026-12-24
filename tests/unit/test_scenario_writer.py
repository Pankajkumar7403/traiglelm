"""Scenario writer against a fake teacher (T2.1d2)."""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.chat_fakes import ScriptedTransport, chat_completion
from tests.fakes import make_git_repo
from triagelm.config import ScenarioConfig, load_teacher_config
from triagelm.data.generation import scenario_writer
from triagelm.data.generation.manifest import ManifestError
from triagelm.data.generation.scenario_drafting import JobResult, similarity, write_job
from triagelm.data.generation.scenario_prompts import JOBS, Job, label_prompt, propose_messages
from triagelm.data.generation.scenario_writer import load_scenario_set, main
from triagelm.data.scenarios import Scenario
from triagelm.inference.client import ChatClient, Transport
from triagelm.inference.http import HttpResponse
from triagelm.schemas import URGENCY_RULES, Intent

ROOT = Path(__file__).resolve().parents[2]
USAGE = {"usage": {"prompt_tokens": 100, "completion_tokens": 40}, "model": "served-qwen"}
# The first job is the first intent, order_status.
ONE = "Customer asks which city the parcel has reached"
TWO = "Buyer wants tracking help because the link shows nothing"
LABELS = {
    "intent": "order_status",
    "urgency": "low",
    "tool": "get_order_status",
    "reason": None,
    "payment_method": None,
}


def _item(situation: str, **change: Any) -> dict[str, Any]:
    rest = {"needs": ["order_id"], "may": [], "products": [], "plans": []}
    return {"situation": situation} | LABELS | rest | change


def _reply(*items: dict[str, Any]) -> HttpResponse:
    return chat_completion(json.dumps({"items": list(items)}), top=USAGE)


def _blind(*changes: dict[str, Any]) -> HttpResponse:
    return _reply(*({"n": n} | LABELS | c for n, c in enumerate(changes, start=1)))


class Run:
    def __init__(self, tmp_path: Path, keep: int = 2) -> None:
        self.out = tmp_path / "out" / "scenarios.json"
        self.repo = make_git_repo(tmp_path / "repo")
        self.settings = tmp_path / "scenarios.yaml"
        self.configure(keep)
        self.argv = ["--config", str(ROOT / "configs" / "teacher.yaml")]
        self.argv += ["--settings", str(self.settings), "--out", str(self.out)]

    def configure(self, keep: int) -> None:
        text = f"proposals: 3\nkeep: {keep}\nmax_similarity: 0.6\n"
        self.settings.write_text(text, encoding="utf-8")

    def __call__(self, transport: ScriptedTransport, *extra: str) -> int:
        env = {"CEREBRAS_API_KEY": "secret-key"}
        argv = [*self.argv, *(extra or ("--trial", "order_status"))]
        return main(argv, transport=transport, env=env, repo=self.repo)

    def situations(self) -> list[str]:
        return [s.situation for s in load_scenario_set(self.out).scenarios()]


def _sent(transport: ScriptedTransport, call: int) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = transport.calls[call][2]["messages"]
    return messages


def test_keeps_the_first_proposals_that_pass_and_records_the_job(tmp_path: Path) -> None:
    third = "Shopper wonders whether dispatch already happened"
    transport = ScriptedTransport(_reply(_item(ONE), _item(TWO), _item(third)), _blind({}, {}, {}))
    run = Run(tmp_path)

    assert run(transport) == 0

    record = load_scenario_set(run.out).jobs["order_status"]
    assert [(s.id, s.situation) for s in record.scenarios] == [
        ("order_status-00", ONE),
        ("order_status-01", TWO),
    ]
    assert (record.drafts, record.prompt_tokens, record.completion_tokens) == (1, 200, 80)
    assert (record.weights, record.served_models) == ("Qwen/Qwen3.8-27B", ("served-qwen",))
    assert "secret-key" not in run.out.read_text(encoding="utf-8")


def test_the_second_labeller_sees_the_situations_and_not_the_labels(tmp_path: Path) -> None:
    transport = ScriptedTransport(_reply(_item(ONE), _item(TWO)), _blind({}, {}))

    Run(tmp_path)(transport)

    system, user = _sent(transport, 1)
    assert system["content"] == label_prompt()
    assert user["content"] == f"1. {ONE}\n2. {TWO}"


@pytest.mark.parametrize(
    "change",
    [
        {"intent": "delivery_delayed"},
        {"urgency": "medium"},
        {"tool": "none"},
        {"reason": "legal"},
        {"payment_method": "upi"},
        {"n": 7},
        {"reason": 5},
    ],
)
def test_a_situation_labelled_differently_the_second_time_is_dropped(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    transport = ScriptedTransport(
        _reply(_item(ONE), _item(TWO)), _blind({}, change), _reply(_item(TWO)), _blind({})
    )
    run = Run(tmp_path)

    assert run(transport) == 0
    assert run.situations() == [ONE, TWO]
    assert "a second labeller" in _sent(transport, 2)[-1]["content"]


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        (_item("Customer asks about order 48213"), "digits or calendar dates"),
        (_item(TWO, tool="cancel_order"), "not allowed"),
        (_item(TWO, intent="delivery_delayed"), "not the one asked for"),
        (_item(TWO, tool="escalate_to_human", reason="repeat_contact"), "not one of the allowed"),
        (_item(TWO, colour="red"), "unknown field"),
        (_item("Customer asks where the Amazon parcel is"), "real company"),
        (_item(f"{ONE} now"), "too similar"),
    ],
)
def test_a_bad_proposal_is_dropped_and_named_in_the_retry_without_quoting_it(
    tmp_path: Path, bad: dict[str, Any], problem: str, caplog: pytest.LogCaptureFixture
) -> None:
    transport = ScriptedTransport(
        _reply(_item(ONE), bad), _blind({}), _reply(_item(TWO)), _blind({})
    )
    run = Run(tmp_path)

    assert run(transport) == 0
    assert run.situations() == [ONE, TWO]
    assert problem in _sent(transport, 2)[-1]["content"]
    assert problem in caplog.text
    assert bad["situation"] not in caplog.text


def test_unusable_replies_are_asked_again_and_a_short_job_keeps_what_it_has(tmp_path: Path) -> None:
    transport = ScriptedTransport(
        chat_completion("", top=USAGE),
        chat_completion("not json", top=USAGE),
        _reply(_item(ONE)),
        chat_completion("not json", top=USAGE),  # no usable labels
        _reply(_item(ONE)),
        _blind({}),
    )
    run = Run(tmp_path)

    assert run(transport) == 0
    assert run.situations() == [ONE]
    assert load_scenario_set(run.out).jobs["order_status"].drafts == 4


def test_empty_replies_and_all_bad_proposals_end_after_the_last_draft(tmp_path: Path) -> None:
    empty, bad = chat_completion("", top=USAGE), _reply(_item(ONE, tool="cancel_order"))
    transport = ScriptedTransport(bad, empty, bad, empty)
    run = Run(tmp_path)

    assert run(transport) == 1
    record = load_scenario_set(run.out).jobs["order_status"]
    assert (record.drafts, record.prompt_tokens, record.scenarios) == (4, 400, ())


TWO_JOBS = ("--trial", "order_status", "delivery_delayed")


def test_a_job_that_keeps_nothing_is_recorded_reported_and_never_rerun(tmp_path: Path) -> None:
    run = Run(tmp_path)
    refused = HttpResponse(401, b"{}")
    with pytest.raises(SystemExit):
        run(ScriptedTransport(*[chat_completion("not json", top=USAGE)] * 4, refused), *TWO_JOBS)

    delayed = {"intent": "delivery_delayed", "urgency": "medium"}
    transport = ScriptedTransport(
        _reply(_item(ONE, **delayed), _item(TWO, **delayed)), _blind(delayed, delayed)
    )
    assert run(transport, *TWO_JOBS) == 1
    assert list(load_scenario_set(run.out).jobs) == ["order_status", "delivery_delayed"]


def test_a_situation_kept_by_an_earlier_job_is_not_repeated(tmp_path: Path) -> None:
    run = Run(tmp_path, keep=1)
    delayed = {"intent": "delivery_delayed", "urgency": "medium"}
    transport = ScriptedTransport(
        _reply(_item(ONE)),
        _blind({}),
        _reply(_item(ONE, **delayed), _item(TWO, **delayed)),
        _blind(delayed, delayed),
    )

    assert run(transport, *TWO_JOBS) == 0
    assert run.situations() == [ONE, TWO]
    listed = _sent(transport, 3)[-1]["content"]
    assert ONE in listed  # mixed in, so the batch is not all from one job
    assert TWO in listed


def test_two_labels_with_the_same_number_count_for_neither(tmp_path: Path) -> None:
    transport = ScriptedTransport(
        _reply(_item(ONE), _item(TWO)), _blind({}, {"n": 1}), _reply(_item(TWO)), _blind({})
    )
    run = Run(tmp_path, keep=1)

    assert run(transport) == 0
    assert run.situations() == [TWO]


def test_a_blind_label_without_every_field_is_not_agreement(tmp_path: Path) -> None:
    partial = {k: v for k, v in LABELS.items() if k != "reason"}
    transport = ScriptedTransport(
        _reply(_item(ONE)), _reply({"n": 1} | partial), _reply(_item(ONE)), _blind({})
    )
    run = Run(tmp_path, keep=1)

    assert run(transport) == 0
    assert load_scenario_set(run.out).jobs["order_status"].drafts == 2


def _run_job(job: Job, transport: Transport, taken: Sequence[str] = ()) -> JobResult:
    config = load_teacher_config(ROOT / "configs" / "teacher.yaml")
    client = ChatClient(config, env={"CEREBRAS_API_KEY": "secret-key"}, transport=transport)
    settings = ScenarioConfig(proposals=3, keep=2, max_similarity=0.6)
    return write_job(client, job, taken, settings, max_drafts=1)


def test_an_escalation_job_takes_any_intent_but_only_its_reason() -> None:
    legal = {"tool": "escalate_to_human", "reason": "legal", "urgency": "high"}
    late, bill = legal | {"intent": "delivery_delayed"}, legal | {"intent": "bill_query"}
    transport = ScriptedTransport(
        _reply(
            _item("Threatens court over parcel delay", **late),
            _item("Insults staff in chat", **(late | {"reason": "abuse"})),
            _item("Lawyer will dispute monthly charges", **bill),
        ),
        _blind(late, bill),
    )

    result = _run_job(Job(None, "legal"), transport)

    assert [s.intent.value for s in result.scenarios] == ["delivery_delayed", "bill_query"]
    assert [s.id for s in result.scenarios] == ["escalate-legal-00", "escalate-legal-01"]


def test_labels_are_matched_to_situations_when_others_are_mixed_in() -> None:
    transport = ScriptedTransport(_reply(_item(ONE), _item(TWO)))
    others = ["Phone stays silent", "Password reset fails", "Loves packaging"]

    def answer(url: str, headers: Any, body: bytes, timeout_s: float) -> HttpResponse:
        if transport.replies:
            return transport(url, headers, body, timeout_s)
        lines = json.loads(body)["messages"][-1]["content"].splitlines()
        assert len(lines) == 4
        return _blind(*({} if line.endswith(TWO) else {"urgency": "high"} for line in lines))

    (kept,) = _run_job(JOBS[0], answer, others).scenarios
    assert kept.situation == TWO


@pytest.mark.parametrize("name", ["EMPTY_REPLY_NUDGE", "label_prompt"])
def test_a_changed_prompt_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    run = Run(tmp_path, keep=1)
    run(ScriptedTransport(_reply(_item(ONE)), _blind({})))
    monkeypatch.setattr(scenario_writer, name, "x" if name.isupper() else lambda: "x")

    with pytest.raises(SystemExit, match="whole set again"):
        run(ScriptedTransport())


def test_a_removed_job_is_not_run_again(tmp_path: Path) -> None:
    run = Run(tmp_path, keep=1)
    delayed = {"intent": "delivery_delayed", "urgency": "medium"}
    second = (_reply(_item(TWO, **delayed)), _blind(delayed, delayed))
    run(ScriptedTransport(_reply(_item(ONE)), _blind({}), *second), *TWO_JOBS)
    raw = json.loads(run.out.read_text(encoding="utf-8"))
    del raw["jobs"]["order_status"]
    run.out.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(SystemExit, match="record is missing"):
        run(ScriptedTransport(), *TWO_JOBS)


def test_a_trial_never_writes_the_kept_file(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--trial", "feedback"], transport=ScriptedTransport(), env={})
    assert "needs its own --out" in capsys.readouterr().err


def test_changed_settings_stop_the_run_before_any_call(tmp_path: Path) -> None:
    run = Run(tmp_path, keep=1)
    run(ScriptedTransport(_reply(_item(ONE)), _blind({})))
    run.configure(keep=2)

    with pytest.raises(SystemExit, match="whole set again"):
        run(ScriptedTransport())


def test_an_edited_or_broken_file_is_refused_without_quoting_it(tmp_path: Path) -> None:
    run = Run(tmp_path, keep=1)
    run(ScriptedTransport(_reply(_item(ONE)), _blind({})))
    text = run.out.read_text(encoding="utf-8")

    run.out.write_text(text.replace("city", "town"), encoding="utf-8")
    with pytest.raises(ManifestError, match=r"\['order_status'\] do not match"):
        load_scenario_set(run.out)

    run.out.write_text(text.replace("which city", "which city 48213"), encoding="utf-8")
    with pytest.raises(ManifestError, match="not a scenario set") as caught:
        load_scenario_set(run.out)
    assert "48213" not in str(caught.value)


def test_an_api_failure_keeps_finished_jobs(tmp_path: Path) -> None:
    transport = ScriptedTransport(_reply(_item(ONE)), _blind({}), HttpResponse(401, b"{}"))
    run = Run(tmp_path, keep=1)

    with pytest.raises(SystemExit, match="finished jobs are kept"):
        run(transport, *TWO_JOBS)
    assert run.situations() == [ONE]


def test_a_setup_error_stops_before_any_call(tmp_path: Path) -> None:
    run = Run(tmp_path)
    run.settings.write_text("keep: 0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="error:"):
        run(ScriptedTransport())


def test_every_intent_and_reason_has_a_job_with_allowed_tools() -> None:
    ids = [job.id for job in JOBS]
    assert len(set(ids)) == len(ids) == 39
    by_id = {job.id: job.tools for job in JOBS}
    assert by_id["order_status"] == {"get_order_status"}
    assert by_id["request_human"] == by_id["escalate-legal"] == {"escalate_to_human"}


def test_prompts_hold_the_definitions_but_no_taxonomy_example_message() -> None:
    taxonomy = (ROOT / "docs" / "TAXONOMY.md").read_text(encoding="utf-8")
    rules_and_intents = taxonomy.split("## Escalation reasons")[0]
    examples = [e for e in re.findall(r'"([^"\n]+)"', rules_and_intents) if len(e.split()) > 2]
    prompts = [label_prompt(), *(m.content for job in JOBS for m in propose_messages(job, 8))]

    assert len(examples) > len(Intent)
    for prompt in prompts:
        assert [e for e in examples if e.lower() in prompt.lower()] == []
        assert "{rules}" not in prompt
    assert all(intent.value in label_prompt() for intent in Intent)


def test_the_prompt_shows_exactly_the_fields_a_proposal_may_have() -> None:
    system = propose_messages(JOBS[0], 8)[0].content
    (item,) = json.loads(system[system.rindex('{"items"') :])["items"]
    assert item.keys() == Scenario.model_fields.keys() - {"id"}


def test_only_jobs_without_escalation_are_told_to_leave_the_reason_empty() -> None:
    asks = {job.id: propose_messages(job, 8)[1].content for job in JOBS}
    told = {job_id for job_id, ask in asks.items() if "Reason is always null" in ask}
    assert told == {job.id for job in JOBS if "escalate_to_human" not in job.tools}


def test_the_teacher_gets_the_urgency_rules_to_propose_and_to_label() -> None:
    for prompt in (propose_messages(JOBS[0], 8)[0].content, label_prompt()):
        assert [rule for rule in URGENCY_RULES if rule not in prompt] == []


def test_similarity_is_word_overlap() -> None:
    assert similarity("late parcel", "Parcel is late!") == 1.0
    assert similarity("The customer wants a refund", "The customer wants a plan") == 0.0
    assert similarity("", "") == 1.0
