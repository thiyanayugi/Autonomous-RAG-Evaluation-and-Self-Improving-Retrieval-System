"""EvalRAG command-line interface."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

app = typer.Typer(
    name="evalrag",
    help="Autonomous RAG Evaluation & Self-Improving Retrieval System",
    rich_markup_mode="rich",
)
console = Console()

DEFAULT_API = os.getenv("EVALRAG_API_URL", "http://localhost:8000/api/v1")


def _api(path: str, base: str = DEFAULT_API) -> str:
    return f"{base.rstrip('/')}/{path.lstrip('/')}"


def _poll_task(client: httpx.Client, status_url: str, timeout: int = 300) -> dict:
    """Poll a task status endpoint until completion or timeout."""
    deadline = time.time() + timeout
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        t = progress.add_task("Waiting for task…")
        while time.time() < deadline:
            resp = client.get(status_url, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            status = data.get("status", "")
            progress.update(t, description=f"Status: [bold]{status}[/bold]")
            if status in ("completed", "failed"):
                return data
            time.sleep(3)
    raise TimeoutError(f"Task did not complete within {timeout}s")


# ── generate ───────────────────────────────────────────────────────────────────

@app.command()
def generate(
    docs: Path = typer.Option(..., "--docs", "-d", help="Directory of source documents"),
    num_questions: int = typer.Option(50, "--num-questions", "-n", help="QA pairs to generate"),
    chunk_size: Optional[int] = typer.Option(None, "--chunk-size"),
    chunk_overlap: Optional[int] = typer.Option(None, "--chunk-overlap"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Save dataset JSON here"),
    api: str = typer.Option(DEFAULT_API, "--api"),
):
    """Generate an evaluation dataset from documents."""
    if not docs.exists():
        console.print(f"[red]Directory not found:[/red] {docs}")
        raise typer.Exit(1)

    payload = {
        "doc_path": str(docs.resolve()),
        "num_questions": num_questions,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }

    with httpx.Client() as client:
        console.print(f"[cyan]Queuing dataset generation…[/cyan]")
        resp = client.post(_api("generate-dataset", api), json=payload, timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        run_id = data["run_id"]
        task_id = data["task_id"]
        console.print(f"  Run ID : [bold]{run_id}[/bold]")
        console.print(f"  Task ID: [bold]{task_id}[/bold]")

        result = _poll_task(client, _api(f"generate-dataset/{task_id}/status", api))

    if result["status"] == "failed":
        console.print(f"[red]Generation failed:[/red] {result.get('error')}")
        raise typer.Exit(1)

    num_gen = result.get("num_generated", "?")
    console.print(f"[green]✓ Generated {num_gen} QA pairs[/green] (run_id: {run_id})")

    if output:
        # Fetch dataset records and write to file
        with httpx.Client() as client:
            try:
                resp = client.get(
                    _api(f"evaluate/{run_id}/summary", api), timeout=10.0
                )
                if resp.status_code == 200:
                    output.write_text(json.dumps(resp.json(), indent=2))
                    console.print(f"[dim]Saved to {output}[/dim]")
            except Exception:
                pass  # Output is best-effort

    return run_id


# ── evaluate ───────────────────────────────────────────────────────────────────

@app.command()
def evaluate(
    run_id: str = typer.Option(..., "--run-id", "-r", help="EvalRun ID with dataset"),
    pipeline: Optional[str] = typer.Option(
        None, "--pipeline", "-p",
        help="External pipeline endpoint. Omit to use internal pipeline.",
    ),
    top_k: Optional[int] = typer.Option(None, "--top-k"),
    api: str = typer.Option(DEFAULT_API, "--api"),
):
    """Run evaluation metrics over an existing dataset."""
    payload = {
        "run_id": run_id,
        "pipeline_endpoint": pipeline,
        "top_k": top_k,
    }

    with httpx.Client() as client:
        console.print(f"[cyan]Queuing evaluation for run {run_id}…[/cyan]")
        resp = client.post(_api("evaluate", api), json=payload, timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        task_id = data["task_id"]
        console.print(f"  Task ID: [bold]{task_id}[/bold]")

        result = _poll_task(client, _api(f"evaluate/{run_id}/summary", api), timeout=600)

    if result.get("status") == "completed":
        _print_eval_summary(result)
    else:
        console.print(f"[yellow]Evaluation status: {result.get('status')}[/yellow]")


def _print_eval_summary(data: dict) -> None:
    table = Table(title=f"Evaluation Summary — {data['run_id'][:8]}…")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right")
    table.add_row("Precision@K", f"{(data.get('avg_precision') or 0):.3f}")
    table.add_row("Faithfulness", f"{(data.get('avg_faithfulness') or 0):.3f}")
    table.add_row("Answer Relevance", f"{(data.get('avg_relevance') or 0):.3f}")
    console.print(table)


# ── analyze ────────────────────────────────────────────────────────────────────

@app.command()
def analyze(
    run_id: str = typer.Option(..., "--run-id", "-r"),
    api: str = typer.Option(DEFAULT_API, "--api"),
):
    """Analyze failure clusters for an evaluated run."""
    with httpx.Client() as client:
        resp = client.get(_api(f"analyze/{run_id}", api), timeout=30.0)
        resp.raise_for_status()
        report = resp.json()

    console.print(f"\n[bold]Failure Report — {run_id[:8]}…[/bold]")
    console.print(f"Evaluated: {report['total_evaluated']} queries")
    console.print(f"Dominant failure: [red]{report.get('dominant_failure', 'None')}[/red]\n")

    for cluster in report["clusters"]:
        console.print(
            f"  [bold]{cluster['cluster_type']}[/bold]: "
            f"{cluster['frequency']} queries ({cluster['frequency_pct']}%)"
        )


# ── optimize ───────────────────────────────────────────────────────────────────

@app.command()
def optimize(
    run_id: str = typer.Option(..., "--run-id", "-r"),
    api: str = typer.Option(DEFAULT_API, "--api"),
):
    """Get optimization suggestions for a run."""
    with httpx.Client() as client:
        resp = client.post(_api("optimize", api), json={"run_id": run_id}, timeout=30.0)
        resp.raise_for_status()
        result = resp.json()

    table = Table(title=f"Optimization Suggestions — {run_id[:8]}…", show_lines=True)
    table.add_column("Priority", style="bold", width=8)
    table.add_column("Title", width=35)
    table.add_column("Impact")
    table.add_column("Addresses")

    priority_style = {"high": "red", "medium": "yellow", "low": "green"}
    for s in result["suggestions"]:
        p = s.get("priority", "medium")
        table.add_row(
            f"[{priority_style.get(p, 'white')}]{p.upper()}[/]",
            s.get("title", ""),
            s.get("estimated_impact", ""),
            s.get("addresses", ""),
        )
    console.print(table)

    if result.get("recommended_config"):
        console.print("\n[bold]Recommended Config:[/bold]")
        console.print_json(json.dumps(result["recommended_config"]))


# ── report ─────────────────────────────────────────────────────────────────────

@app.command()
def report(
    limit: int = typer.Option(20, "--limit", "-l"),
    api: str = typer.Option(DEFAULT_API, "--api"),
):
    """Print a summary report of all evaluation runs."""
    with httpx.Client() as client:
        resp = client.get(_api("report", api), params={"limit": limit}, timeout=15.0)
        resp.raise_for_status()
        data = resp.json()

    console.print(f"\n[bold]EvalRAG Report — {data['total_runs']} total run(s)[/bold]\n")

    table = Table(show_lines=False)
    table.add_column("Run ID", width=12)
    table.add_column("Status")
    table.add_column("Iter", justify="center")
    table.add_column("Precision")
    table.add_column("Faithfulness")
    table.add_column("Relevance")
    table.add_column("Top Failure")

    for r in data["runs"][:limit]:
        table.add_row(
            r["run_id"][:8] + "…",
            r["status"],
            str(r["iteration"]),
            f"{(r['avg_precision'] or 0):.2%}" if r["avg_precision"] else "—",
            f"{(r['avg_faithfulness'] or 0):.2%}" if r["avg_faithfulness"] else "—",
            f"{(r['avg_relevance'] or 0):.2%}" if r["avg_relevance"] else "—",
            r.get("dominant_failure") or "—",
        )
    console.print(table)


# ── run-loop ───────────────────────────────────────────────────────────────────

@app.command(name="run-loop")
def run_loop(
    docs: Path = typer.Option(..., "--docs", "-d"),
    num_questions: int = typer.Option(50, "--num-questions", "-n"),
    max_iterations: int = typer.Option(3, "--max-iter"),
    pipeline: Optional[str] = typer.Option(None, "--pipeline"),
    api: str = typer.Option(DEFAULT_API, "--api"),
):
    """Run the full autonomous eval-optimize loop."""
    if not docs.exists():
        console.print(f"[red]Directory not found:[/red] {docs}")
        raise typer.Exit(1)

    with httpx.Client() as client:
        console.print("[cyan]Starting eval loop…[/cyan]")
        resp = client.post(
            _api("run-loop", api),
            params={
                "doc_path": str(docs.resolve()),
                "num_questions": num_questions,
                "max_iterations": max_iterations,
                "pipeline_endpoint": pipeline,
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        task_id = data["task_id"]
        run_id = data["run_id"]
        console.print(f"  Run ID : [bold]{run_id}[/bold]")
        console.print(f"  Task ID: [bold]{task_id}[/bold]")

        result = _poll_task(
            client,
            _api(f"run-loop/{task_id}/status", api),
            timeout=3600,
        )

    console.print(f"\n[bold green]✓ Loop complete![/bold green]")
    console.print(f"  Iterations:   {result.get('iterations', '?')}")
    console.print(f"  Precision@K:  {(result.get('avg_precision') or 0):.3f}")
    console.print(f"  Faithfulness: {(result.get('avg_faithfulness') or 0):.3f}")
    console.print(f"  Relevance:    {(result.get('avg_relevance') or 0):.3f}")
    console.print(f"\n  View full report: [dim]evalrag report[/dim]")
    console.print(f"  Dashboard:        [dim]streamlit run dashboard/app.py[/dim]")


if __name__ == "__main__":
    app()
