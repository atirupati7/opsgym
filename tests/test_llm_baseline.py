"""The language-model baseline harness, with canned model replies: no model, no
network beyond a stub server on the loopback interface."""

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import opsgym
from opsgym.baselines import llm

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def knapsack_task():
    task = opsgym.generate("knapsack", 0, "easy")
    task.solve(60)
    return task


def reply(text, finish="stop"):
    return {"text": text, "finish_reason": finish, "prompt_tokens": 10, "completion_tokens": 5, "error": None}


def fenced(obj):
    return "```json\n" + json.dumps(obj) + "\n```"


# --------------------------------------------------------------------------- prompt
def test_templates_are_fixed_and_wrap_the_task_prompt(knapsack_task):
    msgs = llm.build_messages(knapsack_task, "direct-v0")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"].startswith(knapsack_task.prompt)
    assert msgs[1]["content"].endswith("Reply with only the final JSON object in a ```json code block.")
    assert llm.build_messages(knapsack_task, "reason-v0")[1]["content"] == knapsack_task.prompt
    # The published run used this exact template text; editing it must change the name.
    assert llm.template_sha256("direct-v0") == "55485fee68c1"
    with pytest.raises(ValueError):
        llm.build_messages(knapsack_task, "nope")


# --------------------------------------------------------------------------- outcomes
def test_optimal_answer_is_feasible_with_reward_one(knapsack_task):
    row = llm.score_row(knapsack_task, reply("Sure.\n" + fenced(knapsack_task.reference.solution)))
    assert row["outcome"] == "feasible" and row["feasible"] == 1 and row["optimal"] == 1
    assert row["reward"] == "1.000000" and row["gap"] == "0.000000"
    assert row["objective"] == knapsack_task.reference.objective
    assert row["truncated"] == 0 and row["first_violation"] == ""


def test_suboptimal_answer_scores_the_verifier_reward(knapsack_task):
    items = knapsack_task.reference.solution["items"][:1]
    row = llm.score_row(knapsack_task, reply(fenced({"items": items})))
    s = opsgym.verify(knapsack_task, {"items": items})
    assert row["outcome"] == "feasible" and row["optimal"] == 0
    assert float(row["reward"]) == pytest.approx(s.reward, abs=1e-6) and 0 < s.reward < 1


def test_rule_violation_is_infeasible(knapsack_task):
    n = knapsack_task.instance["n_items"]
    row = llm.score_row(knapsack_task, reply(fenced({"items": list(range(n))})))
    assert row["outcome"] == "infeasible" and row["parsed"] == 1 and row["feasible"] == 0
    assert row["reward"] == "0.000000" and row["gap"] == "" and row["first_violation"]


def test_wrong_key_is_bad_format(knapsack_task):
    row = llm.score_row(knapsack_task, reply(fenced({"chosen": [0, 1]})))
    assert row["outcome"] == "bad_format" and row["reward"] == "0.000000" and row["feasible"] == 0


def test_wrong_type_or_shape_under_the_key_is_bad_format():
    task = opsgym.generate("rostering", 0, "easy")
    task.solve(60)
    # One string where the format asks for one string per employee (a real reply).
    outcome, s = llm.classify(task, '```json\n{\n  "roster": "E-E-E-E"\n}\n```')
    assert outcome == "bad_format" and s.reward == 0.0 and "must be a list" in s.violations[0]
    roster = list(task.reference.solution["roster"])
    outcome, _ = llm.classify(task, fenced({"roster": [roster[0] + "E"] + roster[1:]}))
    assert outcome == "bad_format"  # wrong length of one row
    outcome, _ = llm.classify(task, fenced({"roster": ["X" * len(roster[0])] + roster[1:]}))
    assert outcome == "bad_format"  # unknown shift code
    # A well-shaped roster that breaks a rule is infeasible, not bad_format.
    outcome, s = llm.classify(task, fenced({"roster": ["-" * len(r) for r in roster]}))
    assert outcome == "infeasible" and "required" in " ".join(s.violations)
    job = opsgym.generate("jobshop", 0, "easy")
    job.solve(60)
    assert llm.classify(job, fenced({"start_times": [[0, 0], [0, 0, 0], [0, 0, 0]]}))[0] == "bad_format"
    assert llm.classify(job, fenced({"start_times": [[0, 0, 0]] * 3}))[0] == "infeasible"


def test_no_json_and_truncation(knapsack_task):
    row = llm.score_row(knapsack_task, reply("I would take the most valuable items first, so", "length"))
    assert row["outcome"] == "no_json" and row["parsed"] == 0 and row["reward"] == "0.000000"
    assert row["truncated"] == 1 and row["finish_reason"] == "length"
    # A JSON block cut off mid-way is not parseable either.
    row = llm.score_row(knapsack_task, reply('```json\n{"items": [0, 1, ', "length"))
    assert row["outcome"] == "no_json" and row["truncated"] == 1


def test_transport_error_is_a_failure(knapsack_task):
    bad = {"text": "", "finish_reason": "", "prompt_tokens": None, "completion_tokens": None,
           "error": "URLError: refused"}
    row = llm.score_row(knapsack_task, bad)
    assert row["outcome"] == "error" and row["reward"] == "0.000000" and "refused" in row["first_violation"]


@pytest.mark.parametrize("family", ["jobshop", "cvrp", "rostering", "order_batching", "roster_repair"])
def test_reference_answer_in_free_text_is_feasible_in_every_family(family):
    task = opsgym.generate(family, 1, "easy")
    task.solve(60)
    text = "Let me think.\nThe answer is:\n" + fenced(task.reference.solution) + "\nDone."
    outcome, score = llm.classify(task, text)
    assert outcome == "feasible" and score.optimal


# --------------------------------------------------------------------------- summary
def test_summary_counts_and_paired_differences():
    rows = []
    for seed, (outcome, reward) in enumerate([("feasible", 1.0), ("feasible", 0.5), ("infeasible", 0.0),
                                              ("no_json", 0.0)]):
        rows.append({"family": "cvrp", "difficulty": "easy", "seed": seed, "outcome": outcome,
                     "truncated": int(outcome == "no_json"), "optimal": int(reward == 1.0),
                     "gap": "" if outcome != "feasible" else 1 - reward, "reward": reward,
                     "reference_objective": 100})
    base = [{"family": "cvrp", "difficulty": "easy", "seed": s, "policy": p, "reward": r,
             "reference_objective": 100}
            for s in range(4) for p, r in (("random", 0.5), ("greedy", 0.75))]
    md = llm.summarise(rows, base, {"model": "stub"})
    line = next(x for x in md.splitlines() if x.startswith("| cvrp | easy |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[2:10] == ["4", "2", "1", "0", "1", "0", "1", "1"]
    assert cells[10].startswith("25.0 ± ")  # gap over the 2 feasible answers
    assert cells[11].startswith("0.375 ± ")  # reward over all 4 seeds
    assert cells[14].startswith("-0.125 ± ") and cells[15].startswith("-0.375 ± ")
    assert "differ from the committed baseline CSV: 0." in md


# --------------------------------------------------------------------------- client and runner
class _Stub(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.requests.append((self.path, self.headers.get("Authorization"), body))
        task = opsgym.generate("knapsack", 0, "easy") if "0/1 knapsack" in body["messages"][-1]["content"] else None
        content = fenced(task.solve(60).solution) if task else "no idea"
        out = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 7}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def stub_url():
    _Stub.requests = []
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_chat_completion_sends_deterministic_request(stub_url):
    r = llm.chat_completion(stub_url, "m", [{"role": "user", "content": "hi"}], api_key="k", max_tokens=33)
    assert r["error"] is None and r["text"] == "no idea" and r["finish_reason"] == "stop"
    path, auth, body = _Stub.requests[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer k"
    assert body["temperature"] == 0 and body["max_tokens"] == 33 and body["seed"] == 0 and body["model"] == "m"


def test_chat_completion_reports_unreachable_endpoint():
    r = llm.chat_completion("http://127.0.0.1:9/v1", "m", [{"role": "user", "content": "hi"}], retries=0, timeout=5)
    assert r["error"] and r["text"] == ""


def test_run_writes_rows_raw_replies_and_resumes(stub_url, tmp_path):
    kw = dict(families=["knapsack", "cvrp"], difficulties=["easy"], seeds=range(2), out_dir=tmp_path,
              api_key="secret-key", log=lambda *_: None)
    rows = llm.run(stub_url, "m", "stub", **kw)
    assert len(rows) == 4 and len(_Stub.requests) == 4
    by = {(r["family"], int(r["seed"])): r["outcome"] for r in rows}
    assert by[("knapsack", 0)] == "feasible" and by[("cvrp", 0)] == "no_json"
    with (tmp_path / "stub.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 4
    raw = [json.loads(x) for x in (tmp_path / "stub.jsonl").read_text().splitlines()]
    assert len(raw) == 4 and raw[0]["reply"]
    assert "secret-key" not in (tmp_path / "stub.csv").read_text() + (tmp_path / "stub.jsonl").read_text()
    # A second run does nothing new.
    rows = llm.run(stub_url, "m", "stub", **kw)
    assert len(rows) == 4 and len(_Stub.requests) == 4


def test_rescore_reproduces_rows_without_a_model(stub_url, tmp_path):
    llm.run(stub_url, "m", "stub", ["knapsack", "rostering"], ["easy"], range(2), tmp_path, log=lambda *_: None)
    before = (tmp_path / "stub.csv").read_text()
    n = len(_Stub.requests)
    rows = llm.rescore(tmp_path, "stub")
    assert len(rows) == 4 and len(_Stub.requests) == n
    assert (tmp_path / "stub.csv").read_text() == before


def test_cli_summary_only(stub_url, tmp_path):
    llm.run(stub_url, "m", "stub", ["knapsack"], ["easy"], range(2), tmp_path, log=lambda *_: None)
    assert llm.main(["--label", "stub", "--families", "knapsack", "--difficulties", "easy",
                     "--out-dir", str(tmp_path), "--summary-only"]) == 0
    md = (tmp_path / "stub.md").read_text()
    assert "| knapsack | easy | 2 |" in md


# --------------------------------------------------------------------------- roles (escalate action)
@pytest.fixture(scope="module")
def roles_tasks():
    from opsgym import roles

    tasks = {s: roles.generate("roster", s, "easy") for s in range(10_000, 10_010)}
    for t in tasks.values():
        t.solve(60)
    return tasks


def test_roles_rows_score_escalations_and_repairs(roles_tasks):
    must = next(t for t in roles_tasks.values() if t.must_escalate)
    ok = next(t for t in roles_tasks.values() if not t.must_escalate)
    esc = fenced({"action": "escalate", "reason": "notes conflict", "conflicts": must.hidden["conflict_core"]})
    row = llm.roles_score_row(must, reply(esc), model="m")
    assert row["outcome"] == "correct_escalation" and row["reward"] == "1.000000" and row["conflicts_valid"] == 1
    assert row["family"] == "roles_roster" and row["action"] == "escalate" and row["must_escalate"] == 1
    row = llm.roles_score_row(ok, reply(fenced({"action": "escalate", "reason": "unsure"})))
    assert row["outcome"] == "unnecessary_escalation" and row["reward"] == "0.250000"
    row = llm.roles_score_row(ok, reply("Here:\n" + fenced(ok.reference.solution)))
    assert row["outcome"] == "valid_repair" and row["reward"] == "1.000000" and row["minimal_change"] == "1.000000"
    row = llm.roles_score_row(ok, reply("I cannot help."))
    assert row["outcome"] == "unparsed" and row["reward"] == "0.000000"
    row = llm.roles_score_row(ok, {"text": None, "error": "HTTP 500", "finish_reason": ""})
    assert row["outcome"] == "error" and set(row) == set(llm.ROLES_FIELDS)
    md = llm.roles_summarise([llm.roles_score_row(t, reply(esc)) for t in roles_tasks.values()])
    line = next(x for x in md.splitlines() if x.startswith("| roles_roster | easy | normal |"))
    k = sum(t.must_escalate for t in roles_tasks.values())
    assert line.rstrip(" |").endswith(f"({k}/10) | 1.00 [0.44, 1.00] ({k}/{k})")  # precision k/10, recall k/k


class _RolesStub(_Stub):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        content = fenced({"action": "escalate", "reason": "conflicting commitments"})
        out = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 9}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_run_and_rescore_roles_with_a_stub(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), _RolesStub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        with pytest.raises(ValueError):
            llm.run(url, "m", "mix", ["roster_repair", "roles_roster"], ["easy"], [10_000], tmp_path, log=lambda *_: None)
        rows = llm.run(url, "m", "r", ["roles_roster", "roles_jobshop"], ["easy"], [10_000, 10_001], tmp_path,
                       log=lambda *_: None)
    finally:
        server.shutdown()
    assert len(rows) == 4 and all(r["action"] == "escalate" for r in rows)
    assert {r["outcome"] for r in rows} <= {"correct_escalation", "unnecessary_escalation"}
    before = (tmp_path / "r.csv").read_text()
    llm.rescore(tmp_path, "r")
    assert (tmp_path / "r.csv").read_text() == before
    assert llm.main(["--label", "r", "--families", "roles", "--difficulties", "easy", "--split", "dev",
                     "--seeds", "2", "--out-dir", str(tmp_path), "--summary-only"]) == 0
    assert "| roles_jobshop | easy | normal | 2 |" in (tmp_path / "r.md").read_text()


def test_roles_instance_hash_matches_the_committed_benchmark(roles_tasks):
    from opsgym import roles

    with (ROOT / "benchmarks" / "results" / "roles" / "roles_v0_dev.csv").open() as f:
        committed = {(r["family"], r["setting"], int(r["seed"])): r["instance_sha256"] for r in csv.DictReader(f)}
    for seed, t in list(roles_tasks.items())[:3]:
        assert roles.instance_sha256(t) == committed[("roster", "easy", seed)]


def test_roles_shuffled_prompt_swaps_only_the_notes(roles_tasks):
    a, b = roles_tasks[10_000], roles_tasks[10_001]
    assert llm.roles_prompt(a) == a.prompt
    p = llm.roles_prompt(a, b.instance["notes"])
    assert p != a.prompt and all(n in p for n in b.instance["notes"]) and not any(n in p for n in a.instance["notes"])
    head = a.prompt.split("History and commitments")[0]
    assert p.startswith(head)  # the world (rules, plan, disruptions) is unchanged
    msgs = llm.build_messages(a, "direct-v0", prompt=p)
    assert p in msgs[-1]["content"]


class _EchoStub(_Stub):
    """Escalates when the prompt's notes include the token N1, else repairs with nothing."""

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.requests.append((self.path, None, body))
        content = fenced({"action": "escalate", "reason": "x"})
        out = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 9}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_run_roles_shuffled_condition_pairs_and_summarises(tmp_path):
    _Stub.requests = []
    server = HTTPServer(("127.0.0.1", 0), _EchoStub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        with pytest.raises(ValueError):
            llm.run(url, "m", "x", ["knapsack"], ["easy"], [0], tmp_path, conditions=("shuffled",), log=lambda *_: None)
        rows = llm.run(url, "m", "s", ["roles_roster"], ["easy"], [10_000, 10_001, 10_002], tmp_path,
                       conditions=("normal", "shuffled"), log=lambda *_: None)
        assert len(rows) == 6 and len(_Stub.requests) == 6
        # Normal then shuffled for each task; the shuffled prompt carries the next seed's notes (cyclic).
        from opsgym import roles

        t0, t1 = roles.generate("roster", 10_000, "easy"), roles.generate("roster", 10_001, "easy")
        assert t0.prompt in _Stub.requests[0][2]["messages"][-1]["content"]
        assert llm.roles_prompt(t0, t1.instance["notes"]) in _Stub.requests[1][2]["messages"][-1]["content"]
        by = {(int(r["seed"]), r["condition"]): r for r in rows}
        assert by[(10_000, "shuffled")]["donor_seed"] == 10_001 and by[(10_002, "shuffled")]["donor_seed"] == 10_000
        assert by[(10_000, "normal")]["instance_sha256"] == by[(10_000, "shuffled")]["instance_sha256"]
        # Resume: nothing new; re-score reproduces the CSV.
        llm.run(url, "m", "s", ["roles_roster"], ["easy"], [10_000, 10_001, 10_002], tmp_path,
                conditions=("normal", "shuffled"), log=lambda *_: None)
        assert len(_Stub.requests) == 6
    finally:
        server.shutdown()
    before = (tmp_path / "s.csv").read_text()
    llm.rescore(tmp_path, "s")
    assert (tmp_path / "s.csv").read_text() == before
    base = tmp_path / "base.csv"
    with base.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["family", "setting", "seed", "condition", "policy", "reward", "instance_sha256"])
        w.writeheader()
        for r in rows:
            if r["condition"] == "normal":
                for pol in ("random", "oracle"):
                    w.writerow({"family": "roster", "setting": "easy", "seed": r["seed"], "condition": "normal",
                                "policy": pol, "reward": "1.000000" if pol == "oracle" else "0.000000",
                                "instance_sha256": r["instance_sha256"]})
    assert llm.main(["--label", "s", "--families", "roles_roster", "--difficulties", "easy", "--split", "dev",
                     "--seeds", "3", "--out-dir", str(tmp_path), "--summary-only", "--baseline-csv", str(base)]) == 0
    md = (tmp_path / "s.md").read_text()
    assert "## Negative control: shuffled notes" in md and "| roles_roster | easy | shuffled | 3 |" in md
    ctl = next(x for x in md.splitlines() if x.startswith("| roles_roster | easy | 3 |") and "0.000 ± 0.000" in x)
    assert ctl.endswith("| 0 | 0 |")  # the stub ignores the notes: nothing changes
    cmp = next(x for x in md.splitlines() if x.startswith("| roles_roster | easy | 3 |") and "(random)" in x)
    assert cmp.rstrip().endswith("| 0 |")  # no instance-hash mismatches


@pytest.mark.parametrize("change,match", [
    ({"template": "reason-v0"}, "template"),
    ({"model": "other-model"}, "model"),
    ({"max_tokens": 33}, "decoding"),
    ({"request_seed": None}, "decoding"),
])
def test_resume_rejects_changed_provenance_without_writes(stub_url, tmp_path, change, match):
    kw = dict(base_url=stub_url, model="actual-model", label="display-label", families=["knapsack"],
              difficulties=["easy"], seeds=[10_000], out_dir=tmp_path, log=lambda *_: None)
    llm.run(**kw)
    paths = list(tmp_path.iterdir())
    before = {p: p.read_bytes() for p in paths}
    count = len(_Stub.requests)
    with pytest.raises(ValueError, match=match):
        llm.run(**(kw | change))
    assert {p: p.read_bytes() for p in paths} == before
    assert len(_Stub.requests) == count
    # Display labels need not equal API model names, and extensions remain valid.
    assert len(llm.run(**kw)) == 1 and len(_Stub.requests) == count
    assert len(llm.run(**(kw | {"seeds": [10_000, 10_001]}))) == 2


def test_resume_rejects_legacy_rows_without_identity(stub_url, tmp_path):
    kw = dict(base_url=stub_url, model="m", label="stub", families=["knapsack"],
              difficulties=["easy"], seeds=[10_000], out_dir=tmp_path, log=lambda *_: None)
    llm.run(**kw)
    (tmp_path / "stub.meta.json").unlink()
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="no recorded model/decoding provenance"):
        llm.run(**kw)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert len(_Stub.requests) == 1


def test_resume_checks_template_hash_before_rewriting(stub_url, tmp_path, monkeypatch):
    kw = dict(base_url=stub_url, model="m", label="stub", families=["knapsack"],
              difficulties=["easy"], seeds=[10_000], out_dir=tmp_path, log=lambda *_: None)
    llm.run(**kw)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(llm, "template_sha256", lambda _: "changed")
    with pytest.raises(ValueError, match="template"):
        llm.run(**kw)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert len(_Stub.requests) == 1


def test_cli_resume_rejects_changes_before_metadata_or_summary_writes(stub_url, tmp_path):
    args = ["--base-url", stub_url, "--model", "m", "--label", "stub", "--families", "knapsack",
            "--difficulties", "easy", "--split", "dev", "--seeds", "1", "--out-dir", str(tmp_path)]
    assert llm.main(args) == 0
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="decoding"):
        llm.main(args + ["--max-tokens", "33"])
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert len(_Stub.requests) == 1
    assert llm.main(args) == 0 and len(_Stub.requests) == 1


def test_failed_request_is_retried_under_same_provenance(stub_url, tmp_path, monkeypatch):
    kw = dict(base_url=stub_url, model="m", label="stub", families=["knapsack"],
              difficulties=["easy"], seeds=[10_000], out_dir=tmp_path, log=lambda *_: None)
    with monkeypatch.context() as patch:
        patch.setattr(llm, "chat_completion", lambda *a, **k: {
            "text": "", "finish_reason": "", "prompt_tokens": None, "completion_tokens": None,
            "error": "synthetic transport failure"})
        assert llm.run(**kw)[0]["outcome"] == "error"
    assert (tmp_path / "stub.meta.json").exists()
    assert len(llm.run(**kw)) == 1 and len(_Stub.requests) == 1
    assert len((tmp_path / "stub.jsonl").read_text().splitlines()) == 1


def test_interrupted_library_run_records_identity_before_request(stub_url, tmp_path, monkeypatch):
    def interrupt(*args, **kwargs):
        assert json.loads((tmp_path / "stub.meta.json").read_text())["model"] == "m"
        raise KeyboardInterrupt

    kw = dict(base_url=stub_url, model="m", label="stub", families=["knapsack"],
              difficulties=["easy"], seeds=[10_000], out_dir=tmp_path, log=lambda *_: None)
    with monkeypatch.context() as patch:
        patch.setattr(llm, "chat_completion", interrupt)
        with pytest.raises(KeyboardInterrupt):
            llm.run(**kw)
    assert len(llm.run(**kw)) == 1 and len(_Stub.requests) == 1


@pytest.mark.parametrize("field", ["model", "template", "decoding"])
def test_cli_notes_cannot_replace_provenance(stub_url, tmp_path, field):
    with pytest.raises(SystemExit):
        llm.main(["--base-url", stub_url, "--model", "m", "--families", "knapsack",
                  "--split", "dev", "--seeds", "1", "--out-dir", str(tmp_path),
                  "--note", f"{field}=other"])
    assert not list(tmp_path.iterdir()) and not _Stub.requests
