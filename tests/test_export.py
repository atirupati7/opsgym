"""Export: rows round-trip, carry their reference, and splits are disjoint."""

import json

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
