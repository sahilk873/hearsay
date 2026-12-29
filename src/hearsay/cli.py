"""Command line: hearsay run | simulate | prompts | stages."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Provenance confusion and sycophancy.")


@app.command()
def run(
    config: Path,
    stage: Annotated[list[str] | None, typer.Option(help="Repeat to pick stages; default is all of them.")] = None,
    force: Annotated[bool, typer.Option(help="Redo stages that have already finished.")] = False,
    out: Path = Path("results"),
) -> None:
    """Run the study described by a config. Finished stages are skipped."""
    from hearsay.config import RunConfig
    from hearsay.pipeline import STAGES, Run

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if unknown := set(stage or []) - set(STAGES):
        raise typer.BadParameter(f"unknown stage {sorted(unknown)}; choose from {list(STAGES)}")
    r = Run(RunConfig.load(config), out)
    r.run(stage, force)
    typer.echo(r.dir)


@app.command()
def stages() -> None:
    """List stages in the order they run."""
    from hearsay.pipeline import STAGES

    typer.echo("\n".join(STAGES))


@app.command()
def simulate(out: Path = Path("docs/figures")) -> None:
    """Validate the behavioural metrics on agents with planted behaviour. No model needed."""
    from hearsay.report import simulate as go

    typer.echo(go(out).round(2).to_string())


@app.command()
def prompts(out: Path = Path("data/prompts.jsonl")) -> None:
    """Write the full prompt set."""
    from collections import Counter

    from hearsay.items import build_items
    from hearsay.prompts import build_prompts, save_prompts

    ps = build_prompts(build_items())
    save_prompts(ps, out)
    typer.echo(f"{len(ps)} prompts -> {out}  {dict(Counter(p.family for p in ps))}")


if __name__ == "__main__":
    app()
