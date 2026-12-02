
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich.text import Text
from rich.rule import Rule

from src.rag_pipeline import RAGPipeline


console = Console()


def display_response(response):
    # Answer panel
    answer_color = "yellow" if response.refused else "green"

    console.print(
        Panel(
            response.answer,
            title="[bold white]Medical Answer[/bold white]",
            border_style=answer_color,
            padding=(1, 2),
        )
    )

    # Citations
    console.print("\n[bold cyan]📚 Sources & Citations[/bold cyan]")

    if response.citations:
        table = Table(
            show_header=True,
            header_style="bold magenta",
            border_style="blue",
        )

        table.add_column("Source", style="cyan")
        table.add_column("Chunk ID", style="green")

        for citation in response.citations:
            table.add_row(citation.source, citation.chunk_id)

        console.print(table)
    else:
        console.print("[dim]No citations available.[/dim]")

    # Retrieval information
    status = (
        "[bold yellow]Refused[/bold yellow]"
        if response.refused
        else "[bold green]Answered[/bold green]"
    )

    console.print(
        Panel(
            f"[bold]Retrieved chunks:[/bold] {response.retrieved_chunks}\n"
            f"[bold]Status:[/bold] {status}",
            title="[bold white]Retrieval Information[/bold white]",
            border_style="blue",
        )
    )


def main():
    console.print(
        Panel(
            Text("MedCite RAG Assistant", justify="center", style="bold cyan"),
            subtitle="[dim]Grounded Medical Knowledge Assistant[/dim]",
            border_style="bright_blue",
            padding=(1, 2),
        )
    )

    console.print(
        "[dim]Ask medical questions based on your textbook collection.[/dim]"
    )
    console.print("[dim]Type 'exit' to quit.[/dim]\n")

    pipeline = RAGPipeline()

    try:
        while True:
            query = Prompt.ask("[bold bright_cyan]Your question[/bold bright_cyan]")

            if query.strip().lower() in {"exit", "quit"}:
                console.print("\n[bold green]Goodbye! 👋[/bold green]")
                break

            if not query.strip():
                console.print("[yellow]Please enter a question.[/yellow]\n")
                continue

            try:
                with console.status(
                    "[bold cyan]Searching textbooks and generating answer...[/bold cyan]",
                    spinner="dots",
                ):
                    response = pipeline.ask(query)

                console.print()
                display_response(response)

            except Exception as error:
                console.print(
                    Panel(
                        f"[bold red]{error}[/bold red]",
                        title="[red]Error[/red]",
                        border_style="red",
                    )
                )

            console.print()
            console.print(Rule(style="dim"))

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
