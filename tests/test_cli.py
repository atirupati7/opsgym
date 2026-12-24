import json

import pytest

from opsgym.cli import main


def test_cli_generate_verify_roundtrip(tmp_path, capsys):
    assert main(["families"]) == 0
    assert "order_batching" in capsys.readouterr().out
    assert main(["generate", "cvrp", "--seed", "2", "--difficulty", "easy", "--solve"]) == 0
    task = json.loads(capsys.readouterr().out)
    (tmp_path / "task.json").write_text(json.dumps(task))
    (tmp_path / "answer.txt").write_text(json.dumps(task["reference"]["solution"]))
    assert main(["verify", str(tmp_path / "task.json"), str(tmp_path / "answer.txt")]) == 0
    score = json.loads(capsys.readouterr().out)
    assert score["optimal"] and score["reward"] == 1.0
    assert (
        main(
            [
                "export",
                "--split",
                "dev",
                "--n",
                "1",
                "--families",
                "knapsack",
                "--difficulties",
                "easy",
                "--out",
                str(tmp_path / "x.jsonl"),
            ]
        )
        == 0
    )
    assert len((tmp_path / "x.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("case", ["missing_task", "bad_json", "wrong_shape", "negative_seed"])
def test_cli_user_errors_are_concise(tmp_path, capsys, case):
    task = tmp_path / "task.json"
    answer = tmp_path / "answer.txt"
    answer.write_text("{}")
    if case == "bad_json":
        task.write_text("{")
    elif case == "wrong_shape":
        task.write_text("{}")
    args = ["generate", "knapsack", "--seed", "-1"] if case == "negative_seed" else ["verify", str(task), str(answer)]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("opsgym: error: ")
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err


def test_cli_unexpected_errors_still_propagate(monkeypatch):
    from opsgym import cli

    def fail(args):
        raise RuntimeError("unexpected bug")

    monkeypatch.setattr(cli, "_families", fail)
    with pytest.raises(RuntimeError, match="unexpected bug"):
        cli.main(["families"])
