"""The command line must parse, and every subcommand must at least show its help."""
import os
import re
import subprocess
import sys

import pytest

from reviewqa.cli import main


def _subcommands():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-m", "reviewqa", "--help"], capture_output=True, text=True, cwd=root)
    assert out.returncode == 0, out.stderr
    m = re.search(r"\{([^}]*)\}", out.stdout)
    return m.group(1).split(",")


def test_every_subcommand_has_working_help():
    cmds = _subcommands()
    assert {"ask", "build", "compare", "compare-products", "eval-questions", "check-qdrant", "serve"} <= set(cmds)
    for c in cmds:
        with pytest.raises(SystemExit) as e:
            main([c, "--help"])
        assert e.value.code == 0, c


def test_eval_questions_runs_end_to_end(capsys):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main(["eval-questions", "--split", "dev", "--gold", os.path.join(root, "data", "question_eval.jsonl"),
          "--followups", os.path.join(root, "data", "followup_eval.jsonl")])
    out = capsys.readouterr().out
    assert '"correct"' in out
