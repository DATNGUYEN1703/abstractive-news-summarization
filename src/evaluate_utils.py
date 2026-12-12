"""ROUGE evaluation, human-rating export, and visualization utilities."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def compute_rouge_scores(
    predictions: list[str],
    references: list[str],
    rouge_metric: Any,
    use_stemmer: bool = True,
) -> dict[str, float]:
    """Compute ROUGE-1/2/L/Lsum scores (%) for English news summarization."""
    clean_preds = [p.strip() for p in predictions]
    clean_refs = [r.strip() for r in references]
    scores = rouge_metric.compute(
        predictions=clean_preds,
        references=clean_refs,
        use_stemmer=use_stemmer,
    )
    return {k: round(float(v) * 100, 2) for k, v in scores.items()}


def export_human_eval_template(
    articles: list[str],
    references: list[str],
    baseline_preds: list[str],
    model_preds: list[str],
    output_path: str | Path,
    n: int = 30,
) -> pd.DataFrame:
    """Export paired Baseline vs. Main Model predictions for manual human rating."""
    count = min(n, len(articles))
    df = pd.DataFrame(
        {
            "Sample_ID": list(range(1, count + 1)),
            "Article": articles[:count],
            "Reference_Summary": references[:count],
            "Baseline_Lead3": baseline_preds[:count],
            "BART_Prediction": model_preds[:count],
            "Lead3_Fluency_1_5": [""] * count,
            "Lead3_Relevance_1_5": [""] * count,
            "Lead3_Factuality_1_5": [""] * count,
            "BART_Fluency_1_5": [""] * count,
            "BART_Relevance_1_5": [""] * count,
            "BART_Factuality_1_5": [""] * count,
            "Error_Category": [""] * count,
            "Error_Notes": [""] * count,
        }
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def plot_training_curves(log_history: list[dict[str, Any]], output_path: str | Path) -> None:
    """Plot training/validation loss and validation ROUGE curves across epochs."""
    train_epochs, train_losses = [], []
    eval_epochs, eval_losses = [], []
    eval_r1, eval_r2, eval_rl = [], [], []

    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            train_epochs.append(entry["epoch"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "epoch" in entry:
            eval_epochs.append(entry["epoch"])
            eval_losses.append(entry["eval_loss"])
            eval_r1.append(entry.get("eval_rouge1", 0.0))
            eval_r2.append(entry.get("eval_rouge2", 0.0))
            eval_rl.append(entry.get("eval_rougeL", 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    if train_losses:
        axes[0].plot(train_epochs, train_losses, marker="o", label="Train Loss")
    if eval_losses:
        axes[0].plot(eval_epochs, eval_losses, marker="s", label="Validation Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    if eval_epochs:
        axes[1].plot(eval_epochs, eval_r1, marker="o", label="ROUGE-1")
        axes[1].plot(eval_epochs, eval_r2, marker="s", label="ROUGE-2")
        axes[1].plot(eval_epochs, eval_rl, marker="^", label="ROUGE-L")
    axes[1].set_title("Validation ROUGE Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROUGE (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rouge_comparison(comparison_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot a side-by-side ROUGE-1/2/L bar chart comparing Baseline and BART."""
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    ax = comparison_df.set_index("Model")[metrics].plot(
        kind="bar",
        figsize=(8, 4.8),
        rot=0,
        edgecolor="black",
    )
    ax.set_title("Test Set Comparison: Lead-3 Baseline vs. Fine-tuned BART")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max(comparison_df[metrics].max()) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax.get_figure().savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(ax.get_figure())
