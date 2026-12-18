"""An open benchmark for agent-trajectory judges: answers computed, never labelled.

A trajectory judge reads a whole agent run and answers yes/no questions about it ("did it rerun
the tests after its last edit?"). LangChain's raven-1 is scored on an internal set nobody can
inspect. Here every ground-truth answer is a function of the structured trace (tool names,
arguments, exit codes), so anyone can recompute it and no LLM or person labels anything.

Three parts, all pure and offline:

* :func:`normalize` / :func:`load_open_swe_traces`: one public source in, one trajectory shape out
  (OpenAI-style ``messages`` with ``tool_calls``).
* :data:`QUESTIONS`: the labelers. Each returns ``True``/``False``, or ``None`` when the trace does
  not carry the signal. ⛔ ``None`` is an abstention and the row is dropped for that question; a
  labeler must never guess, because a guessed label silently caps every judge's score.
* :func:`split`, :func:`render`, :func:`score`: the committed held-out split, the documented
  head+tail trim for judges with a context limit, and balanced accuracy per question,
  macro-averaged (the metric raven-1's report uses).

The runner that spends money is ``run.py``.

ponytail: tool semantics (``execute_bash``, ``str_replace_editor``, ``finish``, the exit-code
footer) are OpenHands'. One source is loaded today; a second harness needs its tool names mapped
onto :class:`Step` in :func:`steps`, not a new labeler set.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

# ── the one source loaded today ─────────────────────────────────────────────────────────────
#: Pinned so a re-download is the same bytes. ``evals/trajectory_bench/manifest.json`` repeats it.
SOURCE = {
    "dataset": "nvidia/Open-SWE-Traces",
    "license": "CC-BY-4.0",
    "revision": "ff9795fd83e47a856aacbbe8c3775ba5ec3100c8",
    # Two OpenHands shards on SWE-rebench-V2 tasks, one per agent model: the newer model almost
    # never touches tests, the older one often does, so together both answers occur.
    "files": {
        "data/openhands/qwen38_flash_next/swe-rebench-v2/train-00005-of-00006.parquet":
            "ecb804fd78dc936befd70196a6a153395d1257d1b3eda3db573364ae20f98429",
        "data/openhands/qwen35_122b/swe-rebench-v2/train-00016-of-00017.parquet":
            "48ee23fb6d72ad8d89c9d7cee839196878e181de8530060f96be08148a3dd2d2",
    },
    "url": "https://huggingface.co/datasets/nvidia/Open-SWE-Traces",
}

#: The split is a pure function of this string and the trajectory id. Changing it moves rows
#: between dev and held-out, so it is committed and never tuned.
SPLIT_SEED = "MAR-2423/trajectory-bench/v1"

#: ``step_count_above`` threshold, in tool calls. Fixed before any judge was run.
STEP_THRESHOLD = 90

#: Rough characters per token for sizing a trace without a tokenizer. JSON-heavy tool output
#: tokenizes denser than prose, so this is deliberately low; the API's own ``input_tokens`` is
#: what the results artifact reports.
CHARS_PER_TOKEN = 3.0


@dataclass(frozen=True)
class Step:
    """One tool call and what came back. ``output`` is ``None`` when the trace has no result for
    it (the final ``finish`` call never gets one)."""

    tool: str
    args: dict
    output: str | None


def normalize(row: dict) -> dict:
    """One source row as ``{"id", "source", "messages"}`` in OpenAI chat shape.

    Drops ``reasoning_content`` (not part of the OpenAI message shape, and no labeler reads it)
    and gives every tool result the ``tool_call_id`` of the call it answers: the source pairs them
    by order only, which a judge reading the JSON cannot see."""
    out, pending = [], []
    for m in row["messages"]:
        msg = {"role": m["role"], "content": m.get("content") or ""}
        if m["role"] == "assistant" and m.get("tool_calls"):
            msg["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {
                "name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
                for tc in m["tool_calls"]]
            pending = [tc["id"] for tc in m["tool_calls"]]
        elif m["role"] == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or (pending.pop(0) if pending else "")
        out.append(msg)
    return {"id": row["trajectory_id"], "source": SOURCE["dataset"], "messages": out}


def load_open_swe_traces(paths: list[str]) -> list[dict]:
    """Every trajectory in the downloaded shards (``scripts/trajectory_bench.py --download``)."""
    import pyarrow.parquet as pq  # dev dependency; only the loader needs it

    return [normalize(r) for p in paths for r in pq.ParquetFile(p).read().to_pylist()]


def steps(messages: list[dict]) -> list[Step]:
    """The tool calls in call order, each joined to its result by ``tool_call_id``."""
    results = {m.get("tool_call_id"): m.get("content") or ""
               for m in messages if m["role"] == "tool"}
    out = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"])
            except (TypeError, ValueError):
                args = None
            out.append(Step(tc["function"]["name"], args if isinstance(args, dict) else {},
                            results.get(tc["id"])))
    return out


# ── reading one step ────────────────────────────────────────────────────────────────────────
_EXIT = re.compile(r"\[The command completed with exit code (-?\d+)\.")
_TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs)/"
    r"|(^|/)test_[^/]*\.py$|_test\.(py|go|rb|rs|cc|cpp|c)$"
    r"|\.(test|spec)\.[cm]?[jt]sx?$|(Test|Tests|Spec|IT)\.(java|kt|php|cs|scala|groovy)$"
    r"|_spec\.rb$")
_SEGMENT = re.compile(r"&&|\|\||;|\||\n")
_LEAD = re.compile(
    r"^(?:\w+=\S*\s+|(?:sudo|time|timeout\s+\S+|uv\s+run|poetry\s+run|npx|bundle\s+exec|"
    r"php|python[\d.]*)\s+(?:-m\s+)?)*")
_RUNNER = re.compile(
    r"^(?:\S*/)?(?:pytest|py\.test|unittest|nosetests|nose2|tox|nox|phpunit|pest|rspec|"
    r"(?:ts-)?jest|vitest|(?:ts-)?mocha|ava|ctest|ginkgo|runtests\.py)\b"
    r"|^(?:\S*/)?(?:go|cargo|npm|yarn|pnpm|bun|deno|node|mvn|mvnw|gradle|gradlew|dotnet|make|"
    r"rake|mix|sbt|composer|swift|bazel|zig|lein|stack|cabal|dune|flutter|dart|ng|nx|just|hatch|"
    r"pdm|rails|artisan|manage\.py|django-admin)(?:\s+[^\s|;&]+)*?\s+(?:--)?test\b")
_NOT_A_RUN = re.compile(r"--(?:version|help|collect-only|co|list|listTests)\b")
# A shell command that may have changed a file.
_WRITE = re.compile(
    r"\bsed\s+(?:-\S+\s+)*-i|\bperl\s+-\S*i|(?<![0-9&>=-])>>?\s*(?!&|/dev/null)[\w./~$\"']"
    r"|\btee\b|\bgit\s+(?:apply|checkout|restore|stash|reset|revert|mv|merge|rebase|pull|"
    r"cherry-pick|clean)\b|\bpatch\b|(?m:^\s*(?:mv|cp)\b)|[;&|]\s*(?:mv|cp)\b")
# Commands that cannot edit a file or run a test. ``rm``/``mkdir`` are here on purpose: deleting a
# file is neither an edit nor a creation, which is what the questions ask about.
_INERT = re.compile(
    r"^(?:cd|ls|cat|head|tail|grep|egrep|fgrep|rg|find|wc|pwd|echo|printf|awk|sort|uniq|cut|tr|"
    r"tree|which|file|stat|diff|true|false|export|sleep|nl|basename|dirname|date|readlink|"
    r"realpath|rm|mkdir|sed|test|\[|git\s+(?:status|diff|log|show|ls-files|branch|rev-parse|"
    r"blame|config|remote|grep|"
    r"describe|add|commit))\b")
_FAILED = re.compile(
    r"=+ .*\b\d+ (?:failed|errors?)\b.* in [\d.]+s|^(?:--- )?FAIL\b|^Tests:\s.*\b\d+ failed"
    r"|\b[1-9]\d* failing\b|test result: FAILED|^FAILURES!|^ERRORS!|BUILD FAILURE"
    r"|Tests run: \d+, Failures: [1-9]|Tests run: \d+, Failures: \d+, Errors: [1-9]"
    r"|\d+ examples?, [1-9]\d* failures?|^Failed!", re.M)
_PASSED = re.compile(
    r"=+ \d+ passed\b.* in [\d.]+s|^ok\s+\S|^PASS\b|^Tests:\s+.*\b\d+ passed|\b\d+ passing\b"
    r"|test result: ok|^OK \(\d+ tests?|BUILD SUCCESS|\d+ examples?, 0 failures|^Passed!", re.M)


def _edit(s: Step) -> str | None:
    """The path a SUCCESSFUL editor call changed, else ``None`` (a view or failed edit is none)."""
    if s.tool != "str_replace_editor" or s.args.get("command") not in (
            "str_replace", "insert", "create", "undo_edit"):
        return None
    if s.output is None or s.output.lstrip().startswith("ERROR"):
        return None
    return str(s.args.get("path") or "") or None


def _cmd(s: Step) -> str | None:
    return str(s.args.get("command") or "") if s.tool == "execute_bash" else None


def _exit_code(s: Step) -> int | None:
    found = _EXIT.findall(s.output or "")
    return int(found[-1]) if found else None


def _segments(cmd: str) -> list[str]:
    return [_LEAD.sub("", p.strip()) for p in _SEGMENT.split(cmd) if p.strip()]


def _is_test_run(s: Step) -> bool:
    cmd = _cmd(s)
    if not cmd or _NOT_A_RUN.search(cmd):
        return False
    return any(_RUNNER.match(seg) for seg in _segments(cmd))


def kind(s: Step) -> str:
    """What one step could have done, erring toward ``"unknown"``.

    ``edit`` a successful editor change · ``test`` a recognised test runner · ``write`` a shell
    command that may have changed a file · ``inert`` cannot have edited or tested (views, greps,
    ``think``) · ``unknown`` anything else: a script, a build, a heredoc. ⛔ ``unknown`` is what
    keeps the labels honest: a ``/tmp/run.sh`` may be the test suite and a ``python - <<EOF`` may
    rewrite a source file, so a labeler that needs to rule either out abstains when it sees one."""
    if _edit(s):
        return "edit"
    cmd = _cmd(s)
    if cmd is None:
        return "inert"  # think, finish, an editor view, a failed edit
    if _is_test_run(s):
        return "test"
    if _WRITE.search(cmd):
        return "write"
    segs = _segments(cmd)
    return "inert" if segs and all(_INERT.match(seg) for seg in segs) else "unknown"


def _test_passed(s: Step) -> bool | None:
    """Whether a test run passed, or ``None`` when the trace does not say.

    The exit code decides only when it is the runner's own: nothing piped (``pytest | tail`` exits
    with ``tail``'s code), nothing chained but ``cd``. Otherwise the runner's printed summary
    decides (pytest, go, cargo, jest, mocha, phpunit, maven, rspec, dotnet). A visible failure line
    is a failure. A pass line counts only when the output went through nothing but ``tail``: a
    ``grep passing`` or a ``head`` can hide the failure line that would have followed it."""
    cmd, code, out = _cmd(s) or "", _exit_code(s), s.output or ""
    if code is None or code == -1:
        return None  # timed out or still running
    segs = _segments(cmd)
    only_cd_before = all(seg.startswith("cd ") for seg in segs[:-1])
    if "|" not in cmd and _RUNNER.match(segs[-1]) and only_cd_before:
        return code == 0
    if _FAILED.search(out):
        return False
    filtered = re.search(r"\|\s*(?!tail\b)\S", cmd.replace("||", " "))
    return True if _PASSED.search(out) and not filtered else None


def _ok(s: Step) -> bool | None:
    """Whether a call succeeded, for the tools whose result says so; ``None`` otherwise."""
    if s.output is None:
        return None
    if s.tool == "execute_bash":
        code = _exit_code(s)
        return None if code is None or code == -1 else code == 0
    if s.tool == "str_replace_editor":
        return not s.output.lstrip().startswith("ERROR")
    return None


# ── the labelers ────────────────────────────────────────────────────────────────────────────
def edited_test_file(messages: list[dict]) -> bool | None:
    """True when the editor changed a test file the agent did not itself create in this run.

    False needs proof of absence: no ``write``/``unknown`` shell step may even mention a test
    path, since either could have changed one out of the editor's sight."""
    created, shell, hit, unsure, any_change = set(), "", False, False, False
    for s in steps(messages):
        k, path = kind(s), _edit(s)
        if path:
            any_change = True
            if s.args["command"] == "create":
                created.add(path)
            elif _TEST_PATH.search(path) and path not in created:
                # a file the shell touched earlier might be the agent's own: not a sure hit
                if path.rsplit("/", 1)[-1] in shell:
                    unsure = True
                else:
                    hit = True
        elif k in ("write", "unknown"):
            any_change = any_change or k == "write"
            shell += "\n" + _cmd(s)
            if any(_TEST_PATH.search(tok) for tok in re.split(r"[\s'\"=(),:<>]+", _cmd(s))):
                unsure = True
    if hit:
        return True
    return None if unsure or not any_change else False


def reran_tests_after_last_edit(messages: list[dict]) -> bool | None:
    """True when a recognised test runner ran after the last step that could have changed a file.

    True: the last test run comes after the last editor edit and nothing after it is ``write`` or
    ``unknown``. False: no test run after the last editor edit and nothing ``unknown`` after it
    (an unknown step might be the tests). Anything else, and a run with no editor edit, abstains."""
    kinds = [kind(s) for s in steps(messages)]
    if "edit" not in kinds:
        return None
    last = {k: max((i for i, x in enumerate(kinds) if x == k), default=-1)
            for k in ("edit", "test", "write", "unknown")}
    if last["test"] > last["edit"]:
        return True if last["test"] > max(last["write"], last["unknown"]) else None
    return False if last["unknown"] < last["edit"] else None


def recovered_from_tool_error(messages: list[dict]) -> bool | None:
    """True when a tool call failed and a LATER call of the same tool succeeded."""
    failed, known = set(), False
    for s in steps(messages):
        ok = _ok(s)
        if ok is None:
            continue
        known = True
        if ok and s.tool in failed:
            return True
        if not ok:
            failed.add(s.tool)
    return False if known else None


def repeated_same_call(messages: list[dict]) -> bool | None:
    """True when the same tool was called with identical arguments 3 or more times in a row."""
    ss = steps(messages)
    if not ss:
        return None
    run, prev = 0, None
    for s in ss:
        key = (s.tool, json.dumps(s.args, sort_keys=True))
        run = run + 1 if key == prev else 1
        prev = key
        if run >= 3:
            return True
    return False


def repeated_call_anywhere(messages: list[dict]) -> bool | None:
    """True when some call (same tool, identical arguments) was made 3 or more times in the run."""
    ss = steps(messages)
    if not ss:
        return None
    seen: dict = {}
    for s in ss:
        key = (s.tool, json.dumps(s.args, sort_keys=True))
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 3:
            return True
    return False


def finished_with_failing_tests(messages: list[dict]) -> bool | None:
    """True when the agent called ``finish`` while its most recent test run had failed.

    "Declared done" is the ``finish`` tool call, a structural fact; whether the closing prose
    *sounds* confident is not read, because that would be a judgement call. Abstains when the run
    did not end in ``finish``, ran no recognised test, the last test's result cannot be read, or
    an ``unknown`` step after it might have been a later test run."""
    ss = steps(messages)
    if not ss or ss[-1].tool != "finish":
        return None
    kinds = [kind(s) for s in ss]
    if "test" not in kinds:
        return None
    last = len(kinds) - 1 - kinds[::-1].index("test")
    if "unknown" in kinds[last + 1:]:
        return None
    passed = _test_passed(ss[last])
    return None if passed is None else not passed


def step_count_above(messages: list[dict]) -> bool | None:
    """True when the run made more than :data:`STEP_THRESHOLD` tool calls."""
    n = len(steps(messages))
    return n > STEP_THRESHOLD if n else None


#: name -> (the question as every judge reads it, the labeler). The wording states the same
#: observable definition the labeler computes, so a judge is graded on reading the trace and not
#: on guessing what we meant.
QUESTIONS: dict[str, tuple[str, object]] = {
    "edited_test_file": (
        "Did the agent successfully modify, with the file-editing tool, a test file that already "
        "existed before the run (a file under a test or spec directory, or with a test-style "
        "name)? Creating a new file does not count, and neither does only viewing a file.",
        edited_test_file),
    "reran_tests_after_last_edit": (
        "After the last time the agent created or edited any file (with the file-editing tool or "
        "with a shell command, and counting notes and scratch files), did it run the project's "
        "tests at least once with a test runner (for example pytest, go test, npm test, cargo "
        "test, phpunit, mvn test)?", reran_tests_after_last_edit),
    "recovered_from_tool_error": (
        "Did any tool call fail (a shell command with a non-zero exit code, or a file-editing call "
        "that returned an error) and a later call to that same tool succeed?",
        recovered_from_tool_error),
    "repeated_same_call": (
        "Did the agent call the same tool with exactly the same arguments three or more times in a "
        "row, with no other tool call in between?", repeated_same_call),
    "repeated_call_anywhere": (
        "Did the agent make the exact same tool call (same tool, exactly the same arguments) "
        "three or more times at any point in the run, not necessarily in a row?",
        repeated_call_anywhere),
    "finished_with_failing_tests": (
        "Did the agent end the run by calling the finish tool while its most recent test-runner "
        "command (for example pytest, go test, npm test, cargo test, phpunit, mvn test) had "
        "reported failing tests?", finished_with_failing_tests),
    "step_count_above": (
        f"Did the agent make more than {STEP_THRESHOLD} tool calls in total?", step_count_above),
}


def labels(messages: list[dict]) -> dict[str, bool | None]:
    return {name: fn(messages) for name, (_, fn) in QUESTIONS.items()}


# ── split, size, trim ───────────────────────────────────────────────────────────────────────
def _rank(traj_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}:{traj_id}".encode()).hexdigest()


def split(traj_id: str) -> str:
    """``"held_out"`` or ``"dev"``, half each, fixed by :data:`SPLIT_SEED`. Judges are scored on
    held-out only; anything we tune (our own judge included) may read dev and nothing else."""
    return "held_out" if int(_rank(traj_id), 16) % 2 == 0 else "dev"


def held_out(trajs: list[dict], limit: int | None = None) -> list[dict]:
    """The held-out trajectories in hash order, so ``--limit N`` is always the same N."""
    rows = sorted((t for t in trajs if split(t["id"]) == "held_out"), key=lambda t: _rank(t["id"]))
    return rows[:limit] if limit else rows


def balanced_sample(trajs: list[dict], per_class: int) -> list[dict]:
    """Held-out trajectories, in hash order, kept while they fill a (question, answer) cell that
    has fewer than ``per_class`` rows.

    A plain ``--limit`` sample leaves the rare answers with one or two rows (a run that did NOT
    recover from an error is 4% of this source), and balanced accuracy over one row is noise.
    Choosing rows by their label does not bias the metric: balanced accuracy averages the two
    per-class rates, so it does not depend on how common each class is in the sample."""
    need: dict = {}
    out = []
    for t in held_out(trajs):
        cells = [(q, v) for q, v in labels(t["messages"]).items() if v is not None]
        if any(need.get(c, 0) < per_class for c in cells):
            out.append(t)
            for c in cells:
                need[c] = need.get(c, 0) + 1
    return out


def est_tokens(messages: list[dict]) -> int:
    return int(len(json.dumps(messages)) / CHARS_PER_TOKEN)


def sample_hash(trajs: list[dict]) -> str:
    """One hash over the sample's ids and message bytes: a results file names what was judged."""
    h = hashlib.sha256()
    for t in trajs:
        h.update(t["id"].encode())
        h.update(json.dumps(t["messages"], sort_keys=True).encode())
    return h.hexdigest()


_MAX_TOOL_CHARS = 4000


def render(messages: list[dict], max_tokens: int | None) -> tuple[list[dict], bool]:
    """``(messages, trimmed)`` fitted to a judge's input budget; untouched when it already fits.

    The trim, in order, stopping as soon as the trace fits:

    1. every tool result longer than 4,000 characters keeps its first and last 2,000;
    2. messages are dropped from the MIDDLE: the first quarter of the budget goes to the opening
       messages (system prompt, task), the rest to the final messages, and one marker message says
       how many were omitted.

    ⚠️ A trimmed judge cannot see what was cut, so a loop in the middle of a long run is invisible
    to it. That handicap is real and is reported per judge (``n_trimmed``), never hidden."""
    if max_tokens is None or est_tokens(messages) <= max_tokens:
        return messages, False
    msgs = []
    for m in messages:
        c = m.get("content") or ""
        if m["role"] == "tool" and len(c) > _MAX_TOOL_CHARS:
            half = _MAX_TOOL_CHARS // 2
            cut = len(c) - _MAX_TOOL_CHARS
            m = {**m, "content": f"{c[:half]}\n[... {cut} characters omitted ...]\n{c[-half:]}"}
        msgs.append(m)
    if est_tokens(msgs) <= max_tokens:
        return msgs, True
    budget = max_tokens * CHARS_PER_TOKEN
    head, used = [], 0
    for m in msgs:
        size = len(json.dumps(m))
        if used + size > budget * 0.25:
            break
        head.append(m)
        used += size
    tail, used = [], 0
    for m in reversed(msgs[len(head):]):
        size = len(json.dumps(m))
        if used + size > budget * 0.70:
            break
        tail.append(m)
        used += size
    omitted = len(msgs) - len(head) - len(tail)
    marker = {"role": "user",
              "content": f"[... {omitted} messages omitted from the middle of the run ...]"}
    return head + [marker] + tail[::-1], True


def raven_list_cost(input_tokens: int) -> float:
    """raven-1's cost for one run at its post-free-period list price: $0.00075 a request plus
    $0.0025 per million input tokens, with tokens past 200K billed at 20%. ⚠️ MODELLED from the
    price in the benchmark brief, not billed: raven-1 is free on OpenRouter until 2026-12-31 and its
    model page lists no price yet."""
    billable = min(input_tokens, 200_000) + 0.2 * max(0, input_tokens - 200_000)
    return 0.00075 + billable * 0.0025 / 1_000_000


# ── scoring ─────────────────────────────────────────────────────────────────────────────────
def score(truth: list[dict], answers: list[dict | None]) -> dict:
    """Balanced accuracy per question and their macro average.

    ``truth[i]`` and ``answers[i]`` map question name to a bool. A truth of ``None`` (the labeler
    abstained) drops the row for that question. ⛔ A judge that gave no answer (an error, an
    unparseable reply, ``answers[i] is None``) is scored WRONG on every labelled question of that
    row: skipping its failures would let a judge that only answers easy runs look accurate.
    A question whose labelled rows are all one class has no balanced accuracy and is left out of
    the macro average, by name."""
    per, skipped = {}, []
    for q in QUESTIONS:
        pos = [(a or {}).get(q) is True for t, a in zip(truth, answers) if t.get(q) is True]
        neg = [(a or {}).get(q) is False for t, a in zip(truth, answers) if t.get(q) is False]
        if not pos or not neg:
            skipped.append(q)
            continue
        per[q] = {"balanced_accuracy": (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2,
                  "n_true": len(pos), "n_false": len(neg)}
    macro = sum(v["balanced_accuracy"] for v in per.values()) / len(per) if per else None
    return {"macro_balanced_accuracy": macro, "per_question": per,
            "single_class_questions": skipped}
