"""The trajectory-judge benchmark's labels are computed and never guessed. 

Each labeler is driven with a hand-built trace for its yes, its no and its abstention, because the
benchmark's whole claim is that an answer is either provable from the trace or withheld. Also pins
the committed split, the head+tail trim, and that a judge's missing answer scores as wrong.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
from pathlib import Path

import pytest

from tjbench import bench as tb

_RUNNER_PATH = Path(__file__).resolve().parents[1] / "run.py"
_spec = importlib.util.spec_from_file_location("trajectory_bench_runner", _RUNNER_PATH)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

OK = "\n[The command completed with exit code 0.]"
FAIL = "\n[The command completed with exit code 1.]"
EDITED = "The file /w/src/a.py has been edited."


def trace(*calls: tuple) -> list[dict]:
    """``(tool, args, output)`` triples as a normalized message list. ``output=None`` leaves the
    call unanswered, as the final ``finish`` is in the source."""
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix it"}]
    for i, (tool, args, output) in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": f"c{i}", "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args)}}]})
        if output is not None:
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": output})
    return msgs


def bash(cmd: str, output: str = OK) -> tuple:
    return ("execute_bash", {"command": cmd}, output)


def edit(path: str, command: str = "str_replace", output: str = EDITED) -> tuple:
    return ("str_replace_editor", {"command": command, "path": path}, output)


FINISH = ("finish", {"message": "done"}, None)
TIMED_OUT = "\n[The command completed with exit code -1.]"
reran = tb.reran_tests_after_last_edit
recovered = tb.recovered_from_tool_error
red_finish = tb.finished_with_failing_tests


def call(cid: str, cmd: str) -> dict:
    return {"id": cid, "type": "function",
            "function": {"name": "execute_bash", "arguments": json.dumps({"command": cmd})}}


# ── normalize / steps ───────────────────────────────────────────────────────────────────────
def test_normalize_pairs_results_to_calls_and_drops_reasoning():
    row = {"trajectory_id": "t1", "messages": [
        {"role": "user", "content": "go", "reasoning_content": None, "tool_calls": None},
        {"role": "assistant", "content": None, "reasoning_content": "hmm",
         "tool_calls": [call("a", "ls"), call("b", "pwd")]},
        {"role": "tool", "content": "x" + OK, "reasoning_content": None, "tool_calls": None},
        {"role": "tool", "content": "/w" + OK, "reasoning_content": None, "tool_calls": None}]}
    t = tb.normalize(row)
    assert t["id"] == "t1" and "reasoning_content" not in json.dumps(t)
    ss = tb.steps(t["messages"])
    assert [(s.args["command"], s.output[:2]) for s in ss] == [("ls", "x\n"), ("pwd", "/w")]


def test_unparseable_arguments_are_an_empty_dict_not_a_crash():
    bad = call("a", "ls")
    bad["function"]["arguments"] = "{not json"
    msgs = [{"role": "assistant", "content": "", "tool_calls": [bad]}]
    assert tb.steps(msgs)[0].args == {}


@pytest.mark.parametrize("cmd,expected", [
    ("cd /w && python -m pytest tests/ -q 2>&1 | tail -5", "test"),
    ("timeout 300 npx ts-mocha test/a.spec.ts", "test"),
    ("go test ./...", "test"),
    ("./vendor/bin/phpunit --filter X", "test"),
    ("mvn -q -o clean test", "test"),
    ("pip install pytest", "unknown"),
    ("pytest --collect-only", "unknown"),
    ("cd /w && git status --short && grep -rn foo src | head", "inert"),
    ("sed -n '1,20p' a.py", "inert"),
    ("sed -i 's/a/b/' a.py", "write"),
    ("cat > /tmp/x.py <<'EOF'\nprint(1)\nEOF", "write"),
    ("python - <<'PY'\nopen('a.py','w').write('x')\nPY", "unknown"),
    ("/tmp/run.sh FooTest", "unknown"),
    ("cargo check 2>&1 | tail -3", "unknown"),
])
def test_kind_errs_toward_unknown(cmd, expected):
    assert tb.kind(tb.Step("execute_bash", {"command": cmd}, OK)) == expected


# ── edited_test_file ────────────────────────────────────────────────────────────────────────
def test_edited_test_file_true_on_existing_test():
    assert tb.edited_test_file(trace(edit("/w/tests/test_a.py"))) is True


def test_edited_test_file_false_when_only_source_changed():
    assert tb.edited_test_file(trace(edit("/w/src/a.py"), bash("pytest"))) is False


def test_edited_test_file_ignores_tests_the_agent_created():
    t = trace(edit("/w/tests/test_new.py", "create", "File created successfully"),
              edit("/w/tests/test_new.py"), edit("/w/src/a.py"))
    assert tb.edited_test_file(t) is False


def test_edited_test_file_ignores_a_failed_edit_and_a_view():
    t = trace(edit("/w/tests/test_a.py", output="ERROR:\nNo replacement was performed"),
              edit("/w/tests/test_a.py", "view", "Here's the result"), edit("/w/src/a.py"))
    assert tb.edited_test_file(t) is False


@pytest.mark.parametrize("cmd", [
    "sed -i 's/1/2/' tests/test_a.py",
    "python - <<'PY'\np='tests/test_a.py'\nopen(p,'w').write('x')\nPY",
    "git checkout tests/",
])
def test_edited_test_file_abstains_when_the_shell_may_have_touched_a_test(cmd):
    assert tb.edited_test_file(trace(edit("/w/src/a.py"), bash(cmd))) is None


def test_edited_test_file_abstains_with_no_file_change_at_all():
    assert tb.edited_test_file(trace(bash("ls"), FINISH)) is None


# ── reran_tests_after_last_edit ─────────────────────────────────────────────────────────────
def test_reran_true_when_tests_follow_the_last_edit():
    assert reran(trace(edit("/w/a.py"), bash("pytest -q"), bash("git diff"), FINISH)) is True


def test_reran_false_when_an_edit_follows_the_last_test():
    assert reran(trace(bash("pytest -q"), edit("/w/a.py"), bash("git diff"), FINISH)) is False


def test_reran_abstains_when_an_unknown_step_might_be_the_tests():
    assert reran(trace(bash("pytest"), edit("/w/a.py"), bash("/tmp/run.sh"))) is None


def test_reran_abstains_when_a_shell_step_after_the_test_might_be_an_edit():
    assert reran(trace(edit("/w/a.py"), bash("pytest"), bash("sed -i s/a/b/ a.py"))) is None
    assert reran(trace(edit("/w/a.py"), bash("pytest"), bash("python fix.py"))) is None


def test_reran_abstains_without_an_edit():
    assert reran(trace(bash("pytest"), FINISH)) is None


# ── recovered_from_tool_error ───────────────────────────────────────────────────────────────
def test_recovered_true_only_for_the_same_tool_later():
    assert recovered(trace(bash("make", FAIL), bash("make"))) is True
    # the success came first, and the other tool's success is not a recovery of bash
    assert recovered(trace(bash("ls"), bash("make", FAIL), edit("/w/a.py"))) is False


def test_recovered_false_with_no_failure_and_none_with_no_readable_result():
    assert recovered(trace(bash("ls"), edit("/w/a.py"))) is False
    assert recovered(trace(("think", {"thought": "x"}, "ok"), FINISH)) is None
    # a timed-out command (exit -1) is neither a failure nor a success
    assert recovered(trace(bash("sleep 99", TIMED_OUT))) is None


# ── repeats ─────────────────────────────────────────────────────────────────────────────────
def test_repeated_same_call_needs_three_in_a_row():
    assert tb.repeated_same_call(trace(bash("ls"), bash("ls"), bash("ls"))) is True
    assert tb.repeated_same_call(trace(bash("ls"), bash("ls"), bash("pwd"), bash("ls"))) is False
    assert tb.repeated_same_call([{"role": "user", "content": "hi"}]) is None


def test_repeated_call_anywhere_counts_non_consecutive_repeats():
    t = trace(bash("ls"), bash("pwd"), bash("ls"), bash("pwd"), bash("ls"))
    assert tb.repeated_call_anywhere(t) is True and tb.repeated_same_call(t) is False
    assert tb.repeated_call_anywhere(trace(bash("ls"), bash("ls"), bash("ls -a"))) is False


# ── finished_with_failing_tests ─────────────────────────────────────────────────────────────
def test_finished_with_failing_tests_reads_the_runners_own_exit_code():
    assert red_finish(trace(edit("/w/a.py"), bash("cd /w && pytest -q", FAIL), FINISH)) is True
    assert red_finish(trace(edit("/w/a.py"), bash("pytest -q", OK), FINISH)) is False


def test_a_piped_exit_code_is_not_trusted_but_a_printed_failure_is():
    red = "  41 passing (61ms)\n  6 failing" + OK
    cmd = "npx mocha 2>&1 | grep -E 'passing|failing'"
    assert red_finish(trace(bash(cmd, red), FINISH)) is True
    green = "Tests:       15 passed, 15 total" + OK
    assert red_finish(trace(bash("npm test 2>&1 | tail -5", green), FINISH)) is False


def test_a_pass_line_behind_a_grep_or_head_is_not_a_pass():
    # `grep passing` would have dropped the "N failing" line, so the trace does not say
    out = "  729 passing (4s)" + OK
    assert red_finish(trace(bash("npm test 2>&1 | grep passing", out), FINISH)) is None
    assert red_finish(trace(bash("npm test 2>&1 | head -5", out), FINISH)) is None
    no_summary = "collected 3 items" + OK
    assert red_finish(trace(bash("pytest | tail -1", no_summary), FINISH)) is None


def test_finished_with_failing_tests_abstentions():
    assert red_finish(trace(bash("pytest -q", FAIL), bash("git diff"))) is None  # no finish
    assert red_finish(trace(edit("/w/a.py"), FINISH)) is None  # no test run
    # a custom script after the last recognised run may be a later test run
    assert red_finish(trace(bash("pytest -q", FAIL), bash("/tmp/run.sh"), FINISH)) is None


def test_the_most_recent_test_run_decides():
    t = trace(bash("pytest -q", FAIL), edit("/w/a.py"), bash("pytest -q", OK), FINISH)
    assert red_finish(t) is False


# ── step_count_above ────────────────────────────────────────────────────────────────────────
def test_step_count_above_is_strictly_more_than_the_threshold():
    at = trace(*[bash(f"echo {i}") for i in range(tb.STEP_THRESHOLD)])
    assert tb.step_count_above(at) is False
    assert tb.step_count_above(at + trace(bash("echo more"))[2:]) is True
    assert tb.step_count_above([{"role": "user", "content": "hi"}]) is None


def test_every_question_has_a_labeler_and_labels_covers_them_all():
    got = tb.labels(trace(edit("/w/a.py"), bash("pytest", OK), FINISH))
    assert set(got) == set(tb.QUESTIONS) and len(tb.QUESTIONS) == 7


# ── split / trim / price / score ────────────────────────────────────────────────────────────
def test_the_split_is_fixed_by_the_committed_seed():
    # Pinned values: if these move, the seed or the hash changed and every published score is void.
    assert tb.SPLIT_SEED == "MAR-2423/trajectory-bench/v1"
    assert [tb.split(f"traj-{i}") for i in range(8)] == [
        "dev", "dev", "held_out", "held_out", "held_out", "held_out", "held_out", "dev"]
    trajs = [{"id": f"traj-{i}", "messages": []} for i in range(40)]
    first = tb.held_out(trajs, 5)
    assert first == tb.held_out(trajs[::-1], 5)
    assert all(tb.split(t["id"]) == "held_out" for t in first)


def test_balanced_sample_fills_the_rare_class_and_stays_in_held_out():
    ids = [f"traj-{i}" for i in range(400) if tb.split(f"traj-{i}") == "held_out"]
    long_run = trace(*[bash(f"echo {i}") for i in range(tb.STEP_THRESHOLD + 1)])
    # only every 10th held-out run is long, so a plain limit of 8 would hold about one of them
    trajs = [{"id": t, "messages": long_run if i % 10 == 0 else trace(bash("ls"))}
             for i, t in enumerate(ids)]
    got = tb.balanced_sample(trajs, 4)
    assert got == tb.balanced_sample(trajs[::-1], 4)  # order of the input does not matter
    above = [tb.step_count_above(t["messages"]) for t in got]
    assert above.count(True) == 4 and above.count(False) >= 4
    assert len(got) < 45 and all(tb.split(t["id"]) == "held_out" for t in got)


def test_render_leaves_a_fitting_trace_alone_and_trims_a_long_one_head_and_tail():
    t = trace(*[bash(f"echo {i}", "x" * 3000) for i in range(40)])
    assert tb.render(t, None) == (t, False) and tb.render(t, 10**9) == (t, False)
    out, trimmed = tb.render(t, 8000)
    assert trimmed and tb.est_tokens(out) <= 8000
    assert out[:2] == t[:2] and out[-1] == t[-1]  # the task and the ending both survive
    assert any("messages omitted from the middle" in m["content"] for m in out)


def test_render_shortens_long_tool_output_before_dropping_messages():
    t = trace(bash("cat big", "A" * 30000 + "TAILMARK"))
    out, trimmed = tb.render(t, 5000)
    assert trimmed and len(out) == len(t) and "characters omitted" in out[-1]["content"]
    assert out[-1]["content"].endswith("TAILMARK")


def test_raven_list_cost_bills_tokens_past_200k_at_a_fifth():
    assert tb.raven_list_cost(0) == pytest.approx(0.00075)
    assert tb.raven_list_cost(200_000) == pytest.approx(0.00075 + 0.0005)
    assert tb.raven_list_cost(1_200_000) == pytest.approx(0.00075 + 0.0005 + 0.0005)


def test_score_is_balanced_accuracy_and_a_missing_answer_is_wrong():
    q = "step_count_above"
    truth = [{q: True}, {q: True}, {q: False}, {q: False}, {q: None}]
    perfect = [{q: True}, {q: True}, {q: False}, {q: False}, {q: True}]
    assert tb.score(truth, perfect)["per_question"][q]["balanced_accuracy"] == 1.0
    # always-yes is 0.5, not the 50% raw accuracy's flattering twin on a skewed set
    assert tb.score(truth, [{q: True}] * 5)["macro_balanced_accuracy"] == 0.5
    # the judge errored on one true row and one false row: both count against it
    holes = [{q: True}, None, {q: False}, {}, {q: True}]
    s = tb.score(truth, holes)
    assert s["per_question"][q] == {"balanced_accuracy": 0.5, "n_true": 2, "n_false": 2}
    assert q not in s["single_class_questions"]
    assert "edited_test_file" in s["single_class_questions"]


def test_a_single_class_question_is_left_out_of_the_macro_average():
    truth = [{"step_count_above": True, "repeated_same_call": False},
             {"step_count_above": False, "repeated_same_call": False}]
    s = tb.score(truth, [{"step_count_above": True, "repeated_same_call": True}] * 2)
    assert "repeated_same_call" in s["single_class_questions"]
    assert s["macro_balanced_accuracy"] == 0.5 and list(s["per_question"]) == ["step_count_above"]


# ── the runner's spend rules ────────────────────────────────────────────────────────────────
LISTING = {"x/pricey": {"pricing": {"prompt": "0.01", "completion": "0.01"},
                        "context_length": 10**7}}


def test_a_judge_with_no_readable_price_is_refused_not_assumed_free():
    day = datetime.date(2026, 12, 17)
    with pytest.raises(SystemExit, match="REFUSED: no price"):
        runner.resolve(runner.parse_judge("chat:nobody/unlisted"), LISTING, day)
    # raven-1 is unlisted but free for a stated period; the day after, it is refused like any other
    free = runner.resolve(runner.parse_judge("decisions:langchain/raven-1"), LISTING, day)
    assert free["prompt_price"] == 0.0 and free["free_until"] == "2026-12-31"
    assert free["max_input_tokens"] is None
    with pytest.raises(SystemExit, match="REFUSED: no price"):
        runner.resolve(runner.parse_judge("decisions:langchain/raven-1"), LISTING,
                       datetime.date(2027, 1, 1))


def test_an_explicit_input_cap_wins_and_the_default_is_under_the_context_length():
    listing = {"a/b": {"pricing": {"prompt": "0", "completion": "0"}, "context_length": 65536}}
    day = datetime.date(2026, 12, 17)
    capped = runner.resolve(runner.parse_judge("chat:a/b@20000"), listing, day)
    default = runner.resolve(runner.parse_judge("chat:a/b"), listing, day)
    assert capped["max_input_tokens"] == 20000 and default["max_input_tokens"] == 55705


def test_the_run_refuses_over_the_hard_cap_before_asking_anything(monkeypatch, tmp_path):
    ids = [f"traj-{i}" for i in range(40) if tb.split(f"traj-{i}") == "held_out"]
    trajs = [{"id": t, "messages": trace(bash("ls", "x" * 9000))} for t in ids]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    monkeypatch.setattr(runner, "load", lambda: trajs)
    monkeypatch.setattr(runner, "price_list", lambda: LISTING)

    def never(*a, **k):
        raise AssertionError("a judge was asked on a run that should have been refused")

    monkeypatch.setattr(runner, "ask", never)
    out = tmp_path / "r.json"
    # --cap 1000 cannot raise the ceiling: 5 runs x ~3K tokens x $0.01 a token is far over $5
    monkeypatch.setattr("sys.argv", ["x", "--judge", "chat:x/pricey", "--limit", "5",
                                     "--cap", "1000", "--out", str(out)])
    with pytest.raises(SystemExit, match="REFUSED: projected"):
        runner.main()
    assert not out.exists()
