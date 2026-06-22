"""Explore random rows from a Hugging Face dataset in the terminal.

Examples:
    uv run python scripts/explore_dataset.py cais/mmlu --config abstract_algebra
    uv run python scripts/explore_dataset.py TIGER-Lab/MMLU-Pro --count 3
    uv run python scripts/explore_dataset.py openai/gsm8k --config main --split test
    uv run python scripts/explore_dataset.py Idavidrein/gpqa \
        --config gpqa_diamond --split train --count 3 --seed 42
"""

from __future__ import annotations

import argparse
import random
import sys
from typing import Any

from datasets import load_dataset
from rich.console import Console
from rich.pretty import Pretty
from rich.table import Table
from rich.text import Text


console = Console()
ANSWER_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show rows from any Hugging Face dataset with Rich."
    )
    parser.add_argument("dataset", help="Hugging Face dataset name or local path")
    parser.add_argument("--config", help="Dataset configuration/subset name")
    parser.add_argument("--split", default="test", help="Dataset split (default: test)")
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of distinct random rows to show (default: 1)",
    )
    parser.add_argument("--seed", type=int, help="Seed for reproducible sampling")
    parser.add_argument(
        "--index",
        type=int,
        help="Show one specific zero-based row instead of sampling",
    )
    return parser.parse_args()


def render_row(
    row: dict[str, Any],
    *,
    dataset_name: str,
    config: str | None,
    split: str,
    index: int,
    position: int,
    total: int,
    seed: int | None,
) -> None:
    number = f"{position}/{total} · " if total > 1 else ""
    location = " / ".join(part for part in (config, split) if part)

    console.print(f"\n[bold cyan]{number}{dataset_name}[/]")
    console.print(f"[dim]{location} · row {index}[/]\n")

    if render_question(row, index=index, seed=seed):
        return

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Field", style="bold magenta", no_wrap=True)
    table.add_column("Value", overflow="fold")
    for field, value in row.items():
        table.add_row(field, Pretty(value, expand_all=True))
    console.print(table)


def render_question(row: dict[str, Any], *, index: int, seed: int | None) -> bool:
    """Render common question-answer schemas, returning whether one was found."""
    question_key = next((key for key in ("question", "Question") if key in row), None)
    if question_key is None:
        return False

    console.print(Text(str(row[question_key]), style="bold"))

    choices: list[str] | None = None
    correct_index: int | None = None
    answer_text: str | None = None

    for choices_key in ("choices", "options"):
        value = row.get(choices_key)
        if isinstance(value, (list, tuple)):
            choices = [str(choice) for choice in value]
            break

    if choices is not None:
        raw_index = row.get("answer_index", row.get("answer"))
        if isinstance(raw_index, int):
            correct_index = raw_index
        elif isinstance(raw_index, str) and raw_index.upper() in ANSWER_LABELS:
            correct_index = ANSWER_LABELS.index(raw_index.upper())
        elif raw_index is not None:
            answer_text = str(raw_index)
    elif "Correct Answer" in row:
        correct = str(row["Correct Answer"])
        choices = [
            correct,
            *(
                str(row[key])
                for key in (
                    "Incorrect Answer 1",
                    "Incorrect Answer 2",
                    "Incorrect Answer 3",
                )
                if key in row
            ),
        ]
        random.Random(f"{seed}:{index}").shuffle(choices)
        correct_index = choices.index(correct)
    elif "answer" in row:
        answer_text = str(row["answer"])

    if choices:
        console.print()
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Label", style="bold yellow", width=3)
        table.add_column("Option")
        for choice_index, choice in enumerate(choices):
            table.add_row(
                f"{ANSWER_LABELS[choice_index]}.",
                Text(choice),
            )
        console.print(table)

    if correct_index is not None and choices and 0 <= correct_index < len(choices):
        console.print(
            Text.assemble(
                "\n",
                (f"Answer: {ANSWER_LABELS[correct_index]}. ", "bold green"),
                choices[correct_index],
            )
        )
    elif answer_text is not None:
        console.print("\n[bold green]Answer[/]")
        console.print(Text(answer_text))
    return True


def main() -> int:
    args = parse_args()
    if args.count < 1:
        console.print("[bold red]--count must be at least 1.[/]")
        return 2
    if args.index is not None and args.count != 1:
        console.print("[bold red]--index cannot be combined with --count.[/]")
        return 2

    try:
        with console.status(f"Loading [bold]{args.dataset}[/]…"):
            dataset = load_dataset(
                args.dataset,
                args.config,
                split=args.split,
            )

        if len(dataset) == 0:
            console.print("[bold red]The selected split is empty.[/]")
            return 1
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
            render_row(
                dataset[index],
                dataset_name=args.dataset,
                config=args.config,
                split=args.split,
                index=index,
                position=position,
                total=len(indices),
                seed=args.seed,
            )
        return 0
    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/]")
        return 130
    except Exception as exc:
        console.print(f"[bold red]Could not load dataset:[/] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
