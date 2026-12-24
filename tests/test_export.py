"""Export: rows round-trip, carry their reference, and splits are disjoint."""

import json
import os
import stat
import subprocess
import sys

import pytest

import opsgym
from opsgym.export import COLUMNS, iter_rows, read_jsonl, row_to_task, to_hf_dataset, write_jsonl
from opsgym.splits import SPLITS, split_of, split_seeds


def test_splits_are_disjoint_and_cover_seeds():
    ranges = sorted(SPLITS.values())
    assert ranges[0][0] == 0
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert hi == lo
    assert split_of(0) == "test" and split_of(10_000) == "dev" and split_of(20_000) == "train"
    assert list(split_seeds("dev", 3)) == [10_000, 10_001, 10_002]
    with pytest.raises(ValueError):
        list(split_seeds("test", 10_001))


def test_jsonl_roundtrip(tmp_path):
    rows = list(iter_rows("dev", 2, families=["cvrp", "roster_repair"], difficulties=["easy"]))
    assert len(rows) == 4 and all(tuple(r) == COLUMNS for r in rows)
    path = tmp_path / "dev.jsonl"
    assert write_jsonl(rows, path) == 4
    back = read_jsonl(path)
    assert back == json.loads(json.dumps(rows))
    for row in back:
        assert row["split"] == "dev"
        task = row_to_task(row)
        assert task == opsgym.generate(row["family"], row["seed"], row["difficulty"])
        s = opsgym.verify(task, row["answer"])
        assert s.optimal and s.reward == 1.0


def test_hf_dataset():
    pytest.importorskip("datasets")
    rows = list(iter_rows("test", 1, families=["knapsack", "jobshop"], difficulties=["easy", "hard"]))
    ds = to_hf_dataset(rows)
    assert len(ds) == 4 and set(ds.column_names) == set(COLUMNS)
    task = row_to_task(ds[0])
    assert opsgym.verify(task, ds[0]["answer"]).reward == 1.0


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", [ValueError("broken row"), KeyboardInterrupt()])
def test_failed_write_preserves_target_and_removes_temporary_file(tmp_path, existing, failure):
    path = tmp_path / "output.jsonl"
    if existing:
        path.write_text("original\n")

    def rows():
        yield {"id": 1}
        raise failure

    with pytest.raises(type(failure)):
        write_jsonl(rows(), path)
    if existing:
        assert path.read_text() == "original\n"
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission modes")
@pytest.mark.parametrize("mask", [0o022, 0o027, 0o077])
def test_new_export_respects_umask(tmp_path, mask):
    path = tmp_path / "output.jsonl"
    # Set umask only in a child: the test runner and other threads are unaffected.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; from opsgym.export import write_jsonl; "
            "os.umask(int(sys.argv[2])); write_jsonl([{'id': 1}], sys.argv[1])",
            str(path),
            str(mask),
        ],
        check=True,
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~mask
    assert read_jsonl(path) == [{"id": 1}]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission modes")
@pytest.mark.parametrize("mode", [0o640, 0o644, 0o664])
def test_overwritten_export_preserves_mode(tmp_path, mode):
    path = tmp_path / "output.jsonl"
    path.write_text("original\n")
    path.chmod(mode)
    assert write_jsonl([{"id": 1}], path) == 1
    assert stat.S_IMODE(path.stat().st_mode) == mode
    assert read_jsonl(path) == [{"id": 1}]
    assert list(tmp_path.iterdir()) == [path]
