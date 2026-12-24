import json

import pytest

from opsgym.cli import main


@pytest.mark.parametrize("option, value", [("--families", "knapsak"), ("--difficulties", "easii")])
def test_export_rejects_unknown_names_before_touching_output(tmp_path, capsys, option, value):
    path = tmp_path / "output.jsonl"
    path.write_text("original\n")
    with pytest.raises(SystemExit) as error:
        main(["export", "--n", "1", option, value, "--out", str(path)])
    assert error.value.code == 2
    assert "choose from" in capsys.readouterr().err
    assert path.read_text() == "original\n"


def test_export_trims_comma_separated_names(tmp_path):
    path = tmp_path / "output.jsonl"
    assert (
        main(
            [
                "export",
                "--split",
                "dev",
                "--n",
                "1",
                "--families",
                "knapsack, cvrp",
                "--difficulties",
                " easy ",
                "--out",
                str(path),
            ]
        )
        == 0
    )
    assert [json.loads(line)["family"] for line in path.read_text().splitlines()] == ["knapsack", "cvrp"]
