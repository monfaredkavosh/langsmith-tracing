#!/usr/bin/env python3
"""
Generate figures for the LangSmith Tracing module.

Produces:
  - trace_anatomy.png   -- Diagram of a trace/run tree with parent-child spans and timing bars
  - debug_workflow.png   -- Flowchart: Identify -> Find Trace -> Isolate Span -> Read I/O -> Diagnose -> Fix
  - token_analysis.png   -- Stacked bar chart of token usage breakdown per pipeline step

Output directory: docs/images/
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG_COLOR = "#1a1a2e"
TEXT_COLOR = "#e0e0e0"
COLORS = ["#4f7cac", "#5a9e8f", "#9b6b9e", "#c47e3a", "#b85450"]
GRID_COLOR = "#2a2a4e"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"


def apply_theme(fig, ax):
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def generate_trace_anatomy():
    """Generate a trace/run tree diagram with timing bars."""
    fig, ax = plt.subplots(figsize=(16, 9))
    apply_theme(fig, ax)
    ax.set_xlim(0, 3500)
    ax.set_ylim(-0.5, 13.5)
    ax.axis("off")

    # Time axis at bottom
    ax.axhline(y=0.2, color=GRID_COLOR, linewidth=1, alpha=0.5, xmin=0.08, xmax=0.95)
    for t in range(0, 3500, 500):
        x_pos = 280 + (t / 3333) * 2800
        ax.text(x_pos, -0.2, f"{t}ms", ha="center", fontsize=7, color=TEXT_COLOR, alpha=0.5)
        ax.plot([x_pos, x_pos], [0.0, 0.4], color=GRID_COLOR, linewidth=0.5, alpha=0.3)

    # Trace data: (name, run_type, depth, start_ms, duration_ms, tokens, color_idx)
    spans = [
        ("clinical_note_pipeline", "chain", 0, 0, 3333, None, 0),
        ("validate_input", "chain", 1, 2, 7, None, 1),
        ("classify_note", "chain", 1, 12, 1245, None, 0),
        ("format_prompt", "prompt", 2, 13, 3, None, 2),
        ("gpt-4o (classify)", "llm", 2, 19, 1208, 347, 3),
        ("parse_json_output", "parser", 2, 1230, 3, None, 2),
        ("extract_entities", "chain", 1, 1262, 1425, None, 0),
        ("format_prompt", "prompt", 2, 1264, 3, None, 2),
        ("gpt-4o (extract)", "llm", 2, 1270, 1387, 525, 3),
        ("generate_summary", "chain", 1, 2692, 625, None, 1),
        ("format_prompt", "prompt", 2, 2694, 4, None, 2),
        ("gpt-4o (summarize)", "llm", 2, 2702, 595, 373, 3),
        ("assemble_output", "chain", 1, 3322, 7, None, 1),
    ]

    row = 12
    bar_height = 0.65
    x_start = 280
    x_scale = 2800 / 3333  # pixels per ms

    for name, run_type, depth, start_ms, dur_ms, tokens, cidx in spans:
        y = row
        x = x_start + start_ms * x_scale
        w = max(dur_ms * x_scale, 8)  # minimum width for visibility

        # Indent based on depth
        indent = depth * 15

        # Draw timing bar
        rect = FancyBboxPatch(
            (x, y - bar_height / 2), w, bar_height,
            boxstyle="round,pad=0.03",
            facecolor=COLORS[cidx],
            edgecolor=TEXT_COLOR,
            linewidth=0.8,
            alpha=0.85,
        )
        ax.add_patch(rect)

        # Label to the left
        type_badge = f"[{run_type}]"
        label = f"{' ' * depth * 2}{name}"
        ax.text(
            indent + 5, y + 0.02, label,
            ha="left", va="center",
            fontsize=8.5, fontweight="bold" if depth == 0 else "normal",
            color=TEXT_COLOR,
        )

        # Duration + tokens on the bar
        if w > 40:
            info = f"{dur_ms}ms"
            if tokens:
                info += f" | {tokens} tok"
            ax.text(
                x + w / 2, y, info,
                ha="center", va="center",
                fontsize=7, color="white", alpha=0.9,
            )
        elif dur_ms > 10:
            ax.text(
                x + w + 5, y, f"{dur_ms}ms",
                ha="left", va="center",
                fontsize=6.5, color=TEXT_COLOR, alpha=0.7,
            )

        row -= 1

    # Legend
    legend_items = [
        ("chain", COLORS[0]),
        ("llm", COLORS[3]),
        ("prompt/parser", COLORS[2]),
        ("utility", COLORS[1]),
    ]
    for i, (label, color) in enumerate(legend_items):
        ax.add_patch(FancyBboxPatch(
            (2700 + i * 200 - 770, 13.3), 15, 0.4,
            boxstyle="round,pad=0.02",
            facecolor=color, edgecolor="none", alpha=0.85,
        ))
        ax.text(
            2700 + i * 200 - 750, 13.5, label,
            ha="left", va="center", fontsize=7.5, color=TEXT_COLOR,
        )

    # Trace ID header
    ax.text(
        5, 13.5,
        "Trace: a1b2c3d4-5678-9abc  |  clinical_note_pipeline  |  Total: 3,333ms  |  1,245 tokens",
        ha="left", va="center",
        fontsize=10, fontweight="bold", color=TEXT_COLOR, alpha=0.8,
    )

    fig.suptitle(
        "Anatomy of a Trace: Run Tree with Timing Spans",
        fontsize=16, fontweight="bold", color=TEXT_COLOR, y=0.97,
    )

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(OUTPUT_DIR / "trace_anatomy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved trace_anatomy.png")


def generate_debug_workflow():
    """Generate a debugging workflow flowchart."""
    fig, ax = plt.subplots(figsize=(16, 6))
    apply_theme(fig, ax)
    ax.set_xlim(-0.5, 16)
    ax.set_ylim(-1, 5.5)
    ax.axis("off")

    steps = [
        ("Identify\nFailure", "Alert, user report,\nor quality drop", COLORS[4]),
        ("Find\nTrace", "Filter by time,\nerror, or user", COLORS[0]),
        ("Isolate\nSpan", "Navigate run tree\nto failing step", COLORS[1]),
        ("Read\nI/O", "Inspect inputs\nand outputs", COLORS[2]),
        ("Diagnose", "Root cause:\nprompt, data, model?", COLORS[3]),
        ("Fix &\nValidate", "Update, test,\nredeploy", COLORS[1]),
    ]

    n = len(steps)
    box_w = 1.8
    box_h = 2.2
    spacing = 2.5
    y_center = 2.5

    for i, (title, desc, color) in enumerate(steps):
        x = 0.5 + i * spacing
        y = y_center - box_h / 2

        rect = FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.15",
            facecolor=color,
            edgecolor=TEXT_COLOR,
            linewidth=2,
            alpha=0.9,
        )
        ax.add_patch(rect)

        # Step number
        ax.text(
            x + 0.2, y + box_h - 0.3, f"{i + 1}",
            ha="center", va="center",
            fontsize=9, color="white", alpha=0.6,
            fontweight="bold",
        )

        # Title
        ax.text(
            x + box_w / 2, y + box_h * 0.6,
            title,
            ha="center", va="center",
            fontsize=12, fontweight="bold", color="white",
        )

        # Description
        ax.text(
            x + box_w / 2, y + box_h * 0.2,
            desc,
            ha="center", va="center",
            fontsize=7.5, color="white", alpha=0.8,
        )

        # Arrow to next step
        if i < n - 1:
            ax.annotate(
                "",
                xy=(x + box_w + spacing - box_w + 0.4, y_center),
                xytext=(x + box_w + 0.1, y_center),
                arrowprops=dict(
                    arrowstyle="->,head_width=0.2,head_length=0.15",
                    color=TEXT_COLOR,
                    lw=2,
                ),
            )

    # Feedback loop arrow from Fix back to Identify
    ax.annotate(
        "",
        xy=(0.5 + box_w / 2, y_center - box_h / 2 - 0.15),
        xytext=(0.5 + (n - 1) * spacing + box_w / 2, y_center - box_h / 2 - 0.15),
        arrowprops=dict(
            arrowstyle="->",
            color=TEXT_COLOR,
            lw=1.5,
            alpha=0.4,
            connectionstyle="arc3,rad=0.3",
            linestyle="dashed",
        ),
    )
    ax.text(
        7.5, 0.15, "Feedback loop: validate fix resolves the issue",
        ha="center", fontsize=8, color=TEXT_COLOR, alpha=0.4, style="italic",
    )

    fig.suptitle(
        "Debugging Workflow: From Failure to Fix",
        fontsize=16, fontweight="bold", color=TEXT_COLOR, y=0.97,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "debug_workflow.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved debug_workflow.png")


def generate_token_analysis():
    """Generate a stacked bar chart of token usage per pipeline step."""
    fig, ax = plt.subplots(figsize=(12, 7))
    apply_theme(fig, ax)

    steps = [
        "validate_input",
        "classify_note\n(format_prompt)",
        "classify_note\n(gpt-4o)",
        "classify_note\n(parse_output)",
        "extract_entities\n(format_prompt)",
        "extract_entities\n(gpt-4o)",
        "generate_summary\n(format_prompt)",
        "generate_summary\n(gpt-4o)",
        "assemble_output",
    ]

    input_tokens = [0, 0, 285, 0, 0, 340, 0, 290, 0]
    output_tokens = [0, 0, 62, 0, 0, 185, 0, 83, 0]

    x = range(len(steps))
    bar_width = 0.55

    bars_in = ax.bar(
        x, input_tokens, bar_width,
        label="Input Tokens",
        color=COLORS[0], edgecolor=TEXT_COLOR, linewidth=0.5, alpha=0.9,
    )
    bars_out = ax.bar(
        x, output_tokens, bar_width,
        bottom=input_tokens,
        label="Output Tokens",
        color=COLORS[3], edgecolor=TEXT_COLOR, linewidth=0.5, alpha=0.9,
    )

    # Value labels
    for i in range(len(steps)):
        total = input_tokens[i] + output_tokens[i]
        if total > 0:
            ax.text(
                i, input_tokens[i] / 2, str(input_tokens[i]),
                ha="center", va="center", fontsize=8, color="white", fontweight="bold",
            )
            ax.text(
                i, input_tokens[i] + output_tokens[i] / 2, str(output_tokens[i]),
                ha="center", va="center", fontsize=8, color="white", fontweight="bold",
            )
            ax.text(
                i, total + 15, f"{total}",
                ha="center", va="bottom", fontsize=8, color=TEXT_COLOR, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(steps, fontsize=8, color=TEXT_COLOR, rotation=30, ha="right")
    ax.set_ylabel("Tokens", fontsize=12, color=TEXT_COLOR)
    ax.set_xlabel("Pipeline Step", fontsize=12, color=TEXT_COLOR)

    ax.legend(
        loc="upper right", fontsize=10,
        facecolor=BG_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR,
    )

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.5, alpha=0.5)
    ax.tick_params(axis="y", colors=TEXT_COLOR)

    # Annotations
    total_tokens = sum(input_tokens) + sum(output_tokens)
    total_input = sum(input_tokens)
    total_output = sum(output_tokens)
    ax.text(
        0.98, 0.95,
        f"Total: {total_tokens} tokens\nInput: {total_input}  |  Output: {total_output}\nEst. cost: $0.0156",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9, color=TEXT_COLOR, alpha=0.7,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=GRID_COLOR, edgecolor=TEXT_COLOR, alpha=0.5),
    )

    fig.suptitle(
        "Token Usage Breakdown per Pipeline Step",
        fontsize=16, fontweight="bold", color=TEXT_COLOR, y=0.97,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUTPUT_DIR / "token_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved token_analysis.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating LangSmith Tracing figures...")
    generate_trace_anatomy()
    generate_debug_workflow()
    generate_token_analysis()
    print("Done.")


if __name__ == "__main__":
    main()
