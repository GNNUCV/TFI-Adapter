"""Test the reproduction schedule and aggregation without datasets or weights."""

import csv
from io import StringIO

from tfi_adapter import METHODS
from tfi_adapter.release import ALL, Job, summary_csv
from tfi_adapter.reproduce import report, schedule


def rows(values, method):
    out = StringIO()
    report(values, method, out)
    return {(r["task"], r["placement"]): r for r in csv.DictReader(StringIO(out.getvalue()))}


def main():
    for method in METHODS:
        planned = list(schedule(method))
        assert len(set(planned)) == len(planned) == 117
        assert {j.seed for j in planned if j.task == "kab"} == (
            {10, 13, 55} if method == "tfi" else {10, 13, 42}
        )
        values = {j.path: j.fold + j.seed / 2 for j in planned}
        table = rows(values, method)
        archived = summary_csv({path: {"score_pct": val} for path, val in values.items()}, method)
        for item in csv.DictReader(StringIO(archived)):
            result = table[item["task"], item["placement"]]
            assert all(item[k] == v for k, v in result.items())
        assert table["esc50", "pfeiffer"]["seed10"] == "8.000000"
        assert len(table) == 16
        assert table["asr_avg", "pfeiffer"]["files"] == "15"
        del values[Job("esc50", "pfeiffer", 10, 5).path]
        partial = rows(values, method)
        assert partial["esc50", "pfeiffer"]["seed10"] == ""
        assert partial["esc50", "pfeiffer"]["mean_pct"] == ""
        assert ("ast_avg", "pfeiffer") not in partial
        assert ("ast_avg", "houlsby") in partial
    subset = {k: j.fold + j.seed / 2 for k, j in ALL.items()
              if j.task != "us8k" or j.seed != 42}
    assert len(subset) == 97
    reference = summary_csv({k: {"score_pct": v} for k, v in subset.items()})
    result = rows(subset, "tfi")
    for r in csv.DictReader(StringIO(reference)):
        got = result[r["task"], r["placement"]]
        assert all(r[k] == v for k, v in got.items())
    assert len(result) == 14
    print("PASS training schedules, incomplete folds, 97-file coverage and macro averages")


if __name__ == "__main__":
    main()
