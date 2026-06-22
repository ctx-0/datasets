"""Display a random MMLU question in the terminal.

Examples:
    uv run python scripts/explore_mmlu.py
    uv run python scripts/explore_mmlu.py --subject abstract_algebra --seed 42
    uv run python scripts/explore_mmlu.py --count 5
    uv run python scripts/explore_mmlu.py --index 10 --hide-answer
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence

from datasets import load_dataset
from rich.console import Console
from rich.markup import escape
from rich.table import Table


DATASET_NAME = "cais/mmlu"
ANSWER_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
console = Console()


def answer_index(answer: int | str, choices: Sequence[str]) -> int:
    """Normalize the answer formats commonly returned by dataset viewers."""
    if isinstance(answer, int):
        index = answer
    elif answer.isdigit():
        index = int(answer)
    else:
        index = ANSWER_LABELS.index(answer.upper())

    if not 0 <= index < len(choices):
        raise ValueError(f"answer index {index} is outside the choice range")
    return index


def render_question(
    row: dict[str, object],
    *,
    index: int,
    split: str,
    show_answer: bool,
    position: int = 1,
    total: int = 1,
) -> None:
    """Render one MMLU row with Rich."""
    question = str(row["question"])
    choices = [str(choice) for choice in row["choices"]]  # type: ignore[union-attr]
    correct = answer_index(row["answer"], choices)  # type: ignore[arg-type]
    subject = str(row.get("subject", "unknown")).replace("_", " ").title()

    number = f"{position}/{total} · " if total > 1 else ""
    console.print(f"\n[bold cyan]{number}{escape(subject)}[/]")
    console.print(f"[dim]{split} row {index}[/]")
    console.print(f"\n[bold]{escape(question)}[/]\n")

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Label", style="bold yellow", width=3)
    table.add_column("Choice")
    for choice_index, choice in enumerate(choices):
        label = ANSWER_LABELS[choice_index]
        style = "bold green" if show_answer and choice_index == correct else None
        table.add_row(f"{label}.", escape(choice), style=style)
    console.print(table)

    if show_answer:
        console.print(
            f"\n[bold green]Answer: {ANSWER_LABELS[correct]}.[/] "
            f"{escape(choices[correct])}\n"
        )
    else:
        console.print("\n[dim]Answer hidden. Omit --hide-answer to reveal it.[/]\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load MMLU from Hugging Face and show one question with Rich."
    )
    parser.add_argument(
        "--subject",
        default="all",
        help="MMLU subject/config name (default: all)",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("test", "validation", "dev", "auxiliary_train"),
        help="Dataset split (default: test)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for reproducible random selection",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of distinct random questions to show (default: 1)",
    )
    parser.add_argument(
        "--index",
        type=int,
        help="Show a specific zero-based row instead of choosing randomly",
    )
    parser.add_argument(
        "--hide-answer",
        action="store_true",
        help="Do not reveal the correct choice",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        with console.status(
            f"Loading [bold]{DATASET_NAME}[/] ({args.subject}/{args.split})…"
        ):
            dataset = load_dataset(DATASET_NAME, args.subject, split=args.split)

        if len(dataset) == 0:
            console.print("[bold red]The selected split is empty.[/]")
            return 1

        if args.count < 1:
            console.print("[bold red]--count must be at least 1.[/]")
            return 2
        if args.index is not None and args.count != 1:
            console.print("[bold red]--index cannot be combined with --count.[/]")
            return 2
        if args.count > len(dataset):
            console.print(
                f"[bold red]--count cannot exceed the {len(dataset)} rows "
                "in this split.[/]"
            )
            return 2

        if args.index is not None and not 0 <= args.index < len(dataset):
            console.print(
                f"[bold red]Index {args.index} is out of range; "
                f"choose 0–{len(dataset) - 1}.[/]"
            )
            return 2

        indices = (
            [args.index]
            if args.index is not None
            else random.Random(args.seed).sample(range(len(dataset)), args.count)
        )
        for position, index in enumerate(indices, start=1):
            render_question(
                dataset[index],
                index=index,
                split=args.split,
                show_answer=not args.hide_answer,
                position=position,
                total=len(indices),
            )
        return 0
    except (ConnectionError, OSError) as exc:
        console.print(f"[bold red]Could not load MMLU:[/] {escape(str(exc))}")
        console.print("Check the network connection and Hugging Face cache.")
        return 1
    except (KeyError, TypeError, ValueError) as exc:
        console.print(f"[bold red]Unexpected MMLU row format:[/] {escape(str(exc))}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
