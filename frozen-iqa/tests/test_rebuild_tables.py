"""The table verifier: it rounds like the paper, passes on the shipped supplement, and exits nonzero when a printed number is wrong."""
import copy
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SUPPLEMENT = Path(__file__).resolve().parents[2] / "supplement"
sys.path.insert(0, str(SCRIPTS))
import rebuild_tables as rt   # noqa: E402
import table_cells            # noqa: E402


def test_printed_precision_rounds_half_up_and_reads_signs_and_percentages():
    p = rt.parse_paper("+0.0068 [+0.0019, -0.0118]")
    assert [x[1] for x in p] == [4, 4, 4] and p[0][3] and not p[2][3]
    assert rt.matches(0.00675, p[0]) and rt.matches(0.00684, p[0]) and not rt.matches(0.00685, p[0]) and not rt.matches(0.00674, p[0])   # half up: [0.00675, 0.00685)
    pc = rt.parse_paper("0% [0%, 8.6%]")
    assert [x[2] for x in pc] == [True] * 3 and rt.matches(8.604, pc[2])


@pytest.mark.skipif(not (SUPPLEMENT / "data" / "stored_summaries.json").exists(), reason="supplement not found next to the package")
def test_table_1_checks_pass_and_a_wrong_printed_number_fails(monkeypatch):
    assert rt.run_all(SUPPLEMENT, "1", 2000) == 0
    wrong = copy.deepcopy(table_cells.CELLS)
    next(c for c in wrong if c["table"] == 1 and c["row"] == "K+depth, blocks 8, 11, 14" and c["col"] == "SRCC")["paper"] = "0.949 [0.942, 0.953]"
    monkeypatch.setattr(table_cells, "CELLS", wrong)
    assert rt.run_all(SUPPLEMENT, "1", 2000) == 1
