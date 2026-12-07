"""Typer + Rich command-line interface for claim-fact-checker."""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer
import uvicorn
from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from fact_checker import __version__
from fact_checker.config import Settings
from fact_checker.db import Database
from fact_checker.models import EvidenceItem, FactCheckRecord, Verdict
from fact_checker.services.pipeline import FactCheckPipeline
from fact_checker.services.retriever import UnsafeURLError

app = typer.Typer(
    name="fact-check",
    help="Verify factual claims against Wikipedia, DuckDuckGo, and reference URLs.",
    no_args_is_help=True,
)

console = Console()

VERDICT_STYLES: dict[Verdict, str] = {
    Verdict.SUPPORTED: "bold green",
    Verdict.REFUTED: "bold red",
    Verdict.MIXED: "bold yellow",
    Verdict.INSUFFICIENT: "bold cyan",
}


def _render_evidence_panel(title: str, items: list[EvidenceItem], border_style: str) -> Panel:
    if not items:
        body = Text("No evidence items in this category.", style="dim")
        return Panel(body, title=title, border_style=border_style, expand=True)

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold", expand=True)
    table.add_column("Source", style="bold", ratio=2)
    table.add_column("Excerpt & Rationale", ratio=5)
    table.add_column("Rel", justify="right", width=5)

    for item in items:
        source_block = Text()
        source_block.append(f"{item.source_title}\n", style="bold white")
        source_block.append(f"[{item.source_type}] ", style="dim")
        source_block.append(item.source_url, style="underline cyan")

        detail_block = Text()
        detail_block.append(item.excerpt)
        if item.rationale:
            detail_block.append(f"\nRationale: {item.rationale}", style="italic dim")

        table.add_row(source_block, detail_block, f"{int(item.relevance_score * 100)}%")

    return Panel(table, title=f"{title} ({len(items)})", border_style=border_style, expand=True)


def render_fact_check(record: FactCheckRecord, target_console: Console | None = None) -> None:
    """Render a full fact-check verdict and side-by-side evidence breakdown."""
    out = target_console or console
    style = VERDICT_STYLES.get(record.verdict, "bold white")

    header = Text()
    header.append("Claim: ", style="bold")
    header.append(f"{record.claim}\n")
    header.append("Verdict: ", style="bold")
    header.append(record.verdict.value, style=style)
    header.append(f"  |  Confidence: {int(record.confidence * 100)}%")
    header.append(f"  |  Analyzer: {record.analyzer_used}")
    if record.id is not None:
        header.append(f"  |  ID: #{record.id}")
    header.append(f"\n\n{record.explanation}")

    if record.search_queries:
        header.append("\n\nQueries: ", style="dim bold")
        header.append(", ".join(record.search_queries), style="dim")
    if record.retrieval_warnings:
        header.append("\nWarnings: ", style="yellow bold")
        header.append(" | ".join(record.retrieval_warnings), style="yellow")

    out.print(Panel(header, title="Fact-Check Verdict", border_style=style))

    supporting_panel = _render_evidence_panel(
        "Supporting Evidence",
        record.supporting_evidence,
        "green",
    )
    conflicting_panel = _render_evidence_panel(
        "Conflicting Evidence",
        record.conflicting_evidence,
        "red",
    )
    out.print(Columns([supporting_panel, conflicting_panel], equal=True, expand=True))

    if record.contextual_evidence:
        out.print(
            _render_evidence_panel(
                "Contextual Evidence",
                record.contextual_evidence,
                "blue",
            )
        )


@app.command()
def check(
    claim: Annotated[str, typer.Argument(help="Factual claim to investigate and verify.")],
    source_url: Annotated[
        list[str] | None,
        typer.Option("--source-url", "-u", help="Optional public reference URL(s) to inspect."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Analyzer backend: auto, heuristic, ollama, gemini, or openai.",
        ),
    ] = None,
    max_sources: Annotated[
        int | None,
        typer.Option("--max-sources", "-n", help="Maximum number of evidence sources to keep."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output instead of Rich formatting."),
    ] = False,
) -> None:
    """Retrieve public evidence and verify a claim."""
    settings = Settings.from_env()
    pipeline = FactCheckPipeline(settings)

    async def _run() -> FactCheckRecord:
        return await pipeline.check_claim(
            claim,
            source_urls=source_url,
            provider=provider,
            max_sources=max_sources,
        )

    try:
        if json_output:
            record = asyncio.run(_run())
            typer.echo(record.model_dump_json(indent=2))
            return

        with console.status("[bold cyan]Retrieving evidence and analyzing stance...[/bold cyan]"):
            record = asyncio.run(_run())
        render_fact_check(record)
    except UnsafeURLError as exc:
        console.print(f"[bold red]Blocked unsafe URL:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        console.print(f"[bold red]Invalid input:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def history(
    limit: Annotated[int, typer.Option("--limit", "-l", min=1, max=200)] = 20,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print JSON history list."),
    ] = False,
) -> None:
    """Show recent fact-check history from SQLite."""
    settings = Settings.from_env()
    db = Database(settings.db_path)

    async def _load():
        await db.initialize()
        return await db.list_fact_checks(limit=limit)

    items = asyncio.run(_load())
    if json_output:
        import json

        typer.echo(json.dumps([item.model_dump() for item in items], indent=2))
        return

    if not items:
        console.print('[dim]No fact checks recorded yet. Run `fact-check check "..."`.[/dim]')
        return

    table = Table(title="Fact-Check History", box=box.ROUNDED, expand=True)
    table.add_column("ID", justify="right", style="cyan", width=5)
    table.add_column("Verdict", width=22)
    table.add_column("Conf", justify="right", width=6)
    table.add_column("Sup/Con", justify="center", width=9)
    table.add_column("Claim", ratio=4)
    table.add_column("Created (UTC)", style="dim", width=20)

    for item in items:
        style = VERDICT_STYLES.get(item.verdict, "white")
        table.add_row(
            str(item.id),
            Text(item.verdict.value, style=style),
            f"{int(item.confidence * 100)}%",
            f"{item.supporting_count}/{item.conflicting_count}",
            item.claim,
            item.created_at,
        )

    console.print(table)


@app.command()
def show(
    fact_check_id: Annotated[int, typer.Argument(help="ID of a previously saved fact check.")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print JSON record."),
    ] = False,
) -> None:
    """Display full evidence and verdict details for a saved fact check."""
    settings = Settings.from_env()
    db = Database(settings.db_path)

    async def _load() -> FactCheckRecord | None:
        await db.initialize()
        return await db.get_fact_check(fact_check_id)

    record = asyncio.run(_load())
    if record is None:
        console.print(f"[bold red]Fact check #{fact_check_id} was not found.[/bold red]")
        raise typer.Exit(code=1)

    if json_output:
        typer.echo(record.model_dump_json(indent=2))
        return

    render_fact_check(record)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Start the FastAPI web dashboard and REST API."""
    console.print(
        f"[bold green]Starting Claim Fact-Checker v{__version__}[/bold green] "
        f"at [underline]http://{host}:{port}[/underline]"
    )
    uvicorn.run("fact_checker.web:app", host=host, port=port, reload=reload)


@app.command()
def version() -> None:
    """Print package version."""
    typer.echo(f"claim-fact-checker {__version__}")
