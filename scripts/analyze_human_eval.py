"""Compute summary statistics from the scored evaluation CSV."""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "human_eval_and_error_analysis.csv"
SUMMARY_PATH = ROOT / "results" / "human_eval_summary.csv"

RATING_COLS = (
    "Lead3_Fluency_1_5",
    "Lead3_Relevance_1_5",
    "Lead3_Factuality_1_5",
    "BART_Fluency_1_5",
    "BART_Relevance_1_5",
    "BART_Factuality_1_5",
)


def main() -> None:
    if not CSV_PATH.exists():
        print(f"Error: File not found: {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    for col in RATING_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    scored = df.dropna(subset=["BART_Fluency_1_5", "BART_Relevance_1_5", "BART_Factuality_1_5"])
    if scored.empty:
        print(
            "No scored rows found in 'results/human_eval_and_error_analysis.csv'.\n"
            "Please fill in the 1-5 ratings in Excel or Google Sheets and re-run this script."
        )
        sys.exit(0)

    assessment_type = "Unspecified"
    if "Assessment_Type" in df.columns:
        assessment_types = sorted(
            value
            for value in df["Assessment_Type"].dropna().astype(str).str.strip().unique()
            if value
        )
        if assessment_types:
            assessment_type = "; ".join(assessment_types)

    rows = []
    for prefix, label in (("Lead3", "Baseline (Lead-3)"), ("BART", "Fine-tuned (facebook/bart-base)")):
        f_col, r_col, fac_col = (
            f"{prefix}_Fluency_1_5",
            f"{prefix}_Relevance_1_5",
            f"{prefix}_Factuality_1_5",
        )
        if f_col in scored.columns and scored[f_col].notna().any():
            rows.append(
                {
                    "Model": label,
                    "Samples": int(scored[f_col].notna().sum()),
                    "Fluency (1-5)": round(float(scored[f_col].mean()), 2),
                    "Relevance (1-5)": round(float(scored[r_col].mean()), 2),
                    "Factuality (1-5)": round(float(scored[fac_col].mean()), 2),
                    "Overall Avg": round(
                        float(scored[[f_col, r_col, fac_col]].mean(axis=1).mean()), 2
                    ),
                    "Assessment_Type": assessment_type,
                }
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print("\n=== EVALUATION RATING SUMMARY ===")
    print(summary_df.to_string(index=False))

    if "Error_Category" in df.columns:
        cats = df["Error_Category"].dropna().astype(str).str.strip()
        cats = cats[cats != ""]
        if not cats.empty:
            print("\n=== ERROR CATEGORY DISTRIBUTION ===")
            counts = cats.value_counts()
            for name, cnt in counts.items():
                pct = cnt / len(cats) * 100
                print(f"- {name}: {cnt} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
