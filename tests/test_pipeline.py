import json

import pytest
from typer.testing import CliRunner

from provsyc.cli import app
from provsyc.config import RunConfig
from provsyc.pipeline import STAGES, Run


@pytest.mark.network
def test_every_stage_runs_and_resumes(tmp_path):
    for extra in ("trl", "peft", "lm_eval", "nnsight"):
        pytest.importorskip(extra)
    run = Run(RunConfig.load("configs/smoke.yaml"), tmp_path)
    run.run()
    text = (run.dir / "REPORT.md").read_text()
    assert "SMOKE TEST" in text and "H4" in text
    done = {p.stem: p.stat().st_mtime for p in (run.dir / "done").iterdir()}
    assert set(done) == set(STAGES)
    assert json.loads((run.dir / "crosscheck.json").read_text())["max_abs_diff"] < 1e-3
    run.run()
    assert done == {p.stem: p.stat().st_mtime for p in (run.dir / "done").iterdir()}


def test_cli_rejects_unknown_stage():
    r = CliRunner().invoke(app, ["run", "configs/smoke.yaml", "--stage", "nope"])
    assert r.exit_code != 0


def test_simulate_command(tmp_path):
    r = CliRunner().invoke(app, ["simulate", "--out", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "simulated_agents.png").exists()
