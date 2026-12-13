"""Phase 3: Evaluation of tagged predictions against data/labeled_sample.csv.

Computes per-field accuracy & macro-F1, renders seaborn confusion-matrix
heatmaps, extracts & categorises 15-20 failure cases, compares prompts/models,
and logs runs to docs/experiment_log.md.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.tagger import (
    DEFAULT_CACHE_DB,
    DEFAULT_MODEL,
    GeminiCaller,
    LLMCaller,
    MockTaggerCaller,
    tag_reviews,
)

FIELDS: list[str] = ["issue_type", "sentiment", "urgency"]

FIELD_LABELS: dict[str, list[str]] = {
    "issue_type": [
        "product_quality",
        "delivery",
        "packaging",
        "pricing",
        "customer_service",
        "skin_reaction_or_safety",
        "other",
        "none",
    ],
    "sentiment": ["positive", "neutral", "negative"],
    "urgency": ["low", "medium", "high"],
}

DEFAULT_MODELS: list[str] = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]


def evaluate_predictions(df: pd.DataFrame) -> dict[str, Any]:
    """Compute accuracy, macro-F1, exact match, and per-class metrics across fields."""
    if df.empty:
        raise ValueError("Cannot evaluate an empty DataFrame.")

    per_field: dict[str, dict[str, Any]] = {}
    accs: list[float] = []
    f1s: list[float] = []

    for field in FIELDS:
        pred_col = f"pred_{field}"
        if field not in df.columns or pred_col not in df.columns:
            raise ValueError(f"Missing required columns '{field}' or '{pred_col}'.")

        y_true = df[field].fillna("__missing__").astype(str).tolist()
        y_pred = df[pred_col].fillna("__missing__").astype(str).tolist()

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(
            f1_score(
                y_true,
                y_pred,
                labels=FIELD_LABELS[field],
                average="macro",
                zero_division=0,
            )
        )
        report = classification_report(
            y_true,
            y_pred,
            labels=FIELD_LABELS[field],
            output_dict=True,
            zero_division=0,
        )
        per_field[field] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "report": report,
        }
        accs.append(acc)
        f1s.append(macro_f1)

    exact_matches = (
        (df["issue_type"].astype(str) == df["pred_issue_type"].fillna("").astype(str))
        & (df["sentiment"].astype(str) == df["pred_sentiment"].fillna("").astype(str))
        & (df["urgency"].astype(str) == df["pred_urgency"].fillna("").astype(str))
    )

    return {
        "n_rows": len(df),
        "per_field": per_field,
        "mean_accuracy": round(sum(accs) / len(accs), 4),
        "mean_macro_f1": round(sum(f1s) / len(f1s), 4),
        "overall_exact_match": round(float(exact_matches.mean()), 4),
    }


def plot_confusion_matrices(
    df: pd.DataFrame,
    output_path: Path,
    title_prefix: str = "",
) -> Path:
    """Render a 1x3 seaborn confusion-matrix heatmap for issue_type, sentiment, urgency."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    for ax, field in zip(axes, FIELDS):
        labels = FIELD_LABELS[field]
        y_true = df[field].fillna("__missing__").astype(str).tolist()
        y_pred = df[f"pred_{field}"].fillna("__missing__").astype(str).tolist()

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{title_prefix}{field} Confusion Matrix".strip())
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def categorize_failure(row: pd.Series) -> str:
    """Heuristically tag the probable root cause of a wrong prediction."""
    text = str(row.get("review_text_lower", row.get("review_text_clean", ""))).lower()

    if any(k in text for k in ("oh great", "wonderful", "just what i wanted")):
        return "sarcasm"
    if any(k in text for k in ("acha", "bahut", "bakwas", "ho gayi", "gaye", "mein")):
        return "hinglish"

    issue_match = row.get("issue_type") == row.get("pred_issue_type")
    sent_match = row.get("sentiment") == row.get("pred_sentiment")
    urg_match = row.get("urgency") == row.get("pred_urgency")

    if issue_match and sent_match and not urg_match:
        return "urgency_calibration"
    if any(k in text for k in ("but ", "however", "except", "though", "ok", "decent")) or (
        issue_match and not sent_match
    ):
        return "mixed_sentiment"
    return "ambiguous_label"


def extract_failure_analysis(
    df: pd.DataFrame,
    max_cases: int = 20,
) -> pd.DataFrame:
    """Extract up to max_cases wrong predictions with error categories."""
    mismatch_mask = (
        (df["issue_type"].astype(str) != df["pred_issue_type"].fillna("").astype(str))
        | (df["sentiment"].astype(str) != df["pred_sentiment"].fillna("").astype(str))
        | (df["urgency"].astype(str) != df["pred_urgency"].fillna("").astype(str))
    )
    wrong = df[mismatch_mask].copy()
    if wrong.empty:
        return pd.DataFrame(
            columns=[
                "review_id",
                "rating",
                "review_text_clean",
                "mismatched_fields",
                "failure_category",
                "true_tags",
                "pred_tags",
            ]
        )

    wrong["failure_category"] = wrong.apply(categorize_failure, axis=1)

    def _diff_fields(row: pd.Series) -> str:
        diffs = [f for f in FIELDS if str(row[f]) != str(row.get(f"pred_{f}", ""))]
        return ", ".join(diffs)

    wrong["mismatched_fields"] = wrong.apply(_diff_fields, axis=1)
    wrong["true_tags"] = wrong.apply(
        lambda r: f"{r['issue_type']} | {r['sentiment']} | {r['urgency']}", axis=1
    )
    wrong["pred_tags"] = wrong.apply(
        lambda r: f"{r['pred_issue_type']} | {r['pred_sentiment']} | {r['pred_urgency']}",
        axis=1,
    )

    cols = [
        "review_id",
        "rating",
        "review_text_clean",
        "mismatched_fields",
        "failure_category",
        "true_tags",
        "pred_tags",
    ]
    return wrong[cols].head(max_cases).reset_index(drop=True)


def build_recommendation(runs: list[dict[str, Any]]) -> str:
    """Generate a concise 3-line accuracy-vs-cost model recommendation."""
    if not runs:
        return "No runs available to compare.\nRun evaluation first.\nRecommendation pending."

    best_acc = max(runs, key=lambda r: (r["mean_macro_f1"], -r["cost_per_1k_usd"]))
    cheapest = min(runs, key=lambda r: (r["cost_per_1k_usd"], -r["mean_macro_f1"]))
    balanced = max(
        runs,
        key=lambda r: r["mean_macro_f1"] - 0.02 * r["cost_per_1k_usd"],
    )

    line1 = (
        f"1. Quality leader: `{best_acc['model']}` ({best_acc['prompt']}) achieved "
        f"{best_acc['mean_accuracy']:.1%} mean accuracy / {best_acc['mean_macro_f1']:.3f} macro-F1 "
        f"at ${best_acc['cost_per_1k_usd']:.4f} per 1k reviews."
    )
    line2 = (
        f"2. Cost leader: `{cheapest['model']}` ({cheapest['prompt']}) ran at "
        f"${cheapest['cost_per_1k_usd']:.4f} per 1k reviews with {cheapest['mean_macro_f1']:.3f} macro-F1."
    )
    line3 = (
        f"3. Recommendation: Use `{balanced['model']}` with prompt `{balanced['prompt']}` as the "
        f"default production-candidate tier for the best accuracy-to-cost tradeoff, and escalate only high-uncertainty edge cases."
    )
    return "\n".join([line1, line2, line3])


def write_experiment_log(
    runs: list[dict[str, Any]],
    log_path: Path,
    failure_df: pd.DataFrame | None = None,
    recommendation: str | None = None,
    is_mock: bool = False,
) -> None:
    """Write experiment comparison table, failure analysis, and 3-line recommendation."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header_note = (
        "> **Offline Dry-Run Output (`--mock`)** — verifies pipeline wiring only; "
        "run with a live `GEMINI_API_KEY` for real model metrics.\n\n"
        if is_mock
        else ""
    )

    lines = [
        "# Experiment Log",
        "",
        "Track every prompt version and model evaluation run against `data/labeled_sample.csv` (200 hand-labelled rows).",
        "",
        header_note.rstrip(),
        "| Run | Model | Prompt | Accuracy | Macro F1 | Avg latency | Cost / 1k reviews | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(
            f"| {r['run_id']} | {r['model']} | {r['prompt']} | "
            f"{r['mean_accuracy']:.1%} | {r['mean_macro_f1']:.3f} | "
            f"{r['avg_latency_ms']:.1f} ms | ${r['cost_per_1k_usd']:.4f} | {r['notes']} |"
        )

    lines.extend(["", "## Per-Field Breakdown", ""])
    lines.extend(
        [
            "| Run | issue_type Acc / F1 | sentiment Acc / F1 | urgency Acc / F1 | Exact Match (all 3) |",
            "|---|---|---|---|---|",
        ]
    )
    for r in runs:
        pf = r["per_field"]
        lines.append(
            f"| {r['run_id']} | "
            f"{pf['issue_type']['accuracy']:.1%} / {pf['issue_type']['macro_f1']:.3f} | "
            f"{pf['sentiment']['accuracy']:.1%} / {pf['sentiment']['macro_f1']:.3f} | "
            f"{pf['urgency']['accuracy']:.1%} / {pf['urgency']['macro_f1']:.3f} | "
            f"{r['overall_exact_match']:.1%} |"
        )

    if recommendation:
        lines.extend(["", "## Model Comparison Recommendation", "", recommendation])

    if failure_df is not None and not failure_df.empty:
        cat_counts = failure_df["failure_category"].value_counts().to_dict()
        lines.extend(
            [
                "",
                f"## Failure Analysis ({len(failure_df)} Sampled Wrong Predictions)",
                "",
                f"Category breakdown: `{json.dumps(cat_counts)}`",
                "",
                "| Review ID | Rating | Failure Category | Mismatched | Ground Truth | Prediction | Text |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for _, row in failure_df.iterrows():
            snippet = str(row["review_text_clean"]).replace("|", "/")[:90]
            lines.append(
                f"| {row['review_id']} | {row['rating']} | {row['failure_category']} | "
                f"{row['mismatched_fields']} | `{row['true_tags']}` | `{row['pred_tags']}` | {snippet}... |"
            )

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_single_eval(
    input_csv: Path,
    run_id: str,
    model: str,
    prompt: str,
    avg_latency_ms: float = 0.0,
    cost_per_1k_usd: float = 0.0,
    notes: str = "",
    fig_dir: Path = Path("docs/figures"),
    out_dir: Path = Path("data/processed"),
) -> tuple[dict[str, Any], pd.DataFrame, Path]:
    """Evaluate an already-tagged CSV and generate confusion matrix + failure CSV."""
    df = pd.read_csv(input_csv)
    metrics = evaluate_predictions(df)
    cm_path = plot_confusion_matrices(
        df,
        output_path=fig_dir / f"confusion_matrix_{run_id}.png",
        title_prefix=f"{run_id}: ",
    )
    failures = extract_failure_analysis(df, max_cases=20)
    failures.to_csv(out_dir / f"failure_analysis_{run_id}.csv", index=False)

    run_record = {
        "run_id": run_id,
        "model": model,
        "prompt": prompt,
        "avg_latency_ms": avg_latency_ms,
        "cost_per_1k_usd": cost_per_1k_usd,
        "notes": notes,
        **metrics,
    }
    return run_record, failures, cm_path


def run_benchmark_suite(
    labeled_csv: Path = Path("data/labeled_sample.csv"),
    prompts: list[str] | None = None,
    models: list[str] | None = None,
    mock: bool = False,
    concurrency: int = 5,
    bypass_cache: bool = False,
    out_dir: Path = Path("data/processed"),
    fig_dir: Path = Path("docs/figures"),
    experiment_log_path: Path = Path("docs/experiment_log.md"),
) -> dict[str, Any]:
    """Run prompt ablation (v1, v2, v3) and model comparison on labeled_sample.csv."""
    prompts = prompts or ["v1", "v2", "v3"]
    models = models or DEFAULT_MODELS

    df = pd.read_csv(labeled_csv)
    caller: LLMCaller = MockTaggerCaller() if mock else GeminiCaller()
    cache_db = Path("data/cache/mock_tagger_cache.db") if mock else DEFAULT_CACHE_DB

    runs: list[dict[str, Any]] = []
    tagged_outputs: dict[str, pd.DataFrame] = {}

    # 1. Prompt ablation on the default/primary model (first or DEFAULT_MODEL)
    primary_model = DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]
    for i, prompt_ver in enumerate(prompts, start=1):
        run_id = f"P{i}_{prompt_ver}"
        tagged_df, tag_summary = tag_reviews(
            df,
            caller=caller,
            prompt_version=prompt_ver,
            model=primary_model,
            text_col="review_text_clean",
            concurrency=concurrency,
            cache_db=cache_db,
            bypass_cache=bypass_cache,
        )
        tagged_path = out_dir / f"tagged_{run_id}.csv"
        tagged_path.parent.mkdir(parents=True, exist_ok=True)
        tagged_df.to_csv(tagged_path, index=False)

        metrics = evaluate_predictions(tagged_df)
        plot_confusion_matrices(
            tagged_df,
            output_path=fig_dir / f"confusion_matrix_{run_id}.png",
            title_prefix=f"{run_id} ({primary_model}): ",
        )
        notes = f"Prompt {prompt_ver} ablation ({tag_summary['succeeded']}/{tag_summary['total_rows']} valid)"
        runs.append(
            {
                "run_id": run_id,
                "model": primary_model,
                "prompt": prompt_ver,
                "avg_latency_ms": tag_summary["avg_latency_ms"],
                "cost_per_1k_usd": tag_summary["cost_per_1k_usd"],
                "notes": notes,
                **metrics,
            }
        )
        tagged_outputs[run_id] = tagged_df

    # Pick best prompt from ablation for multi-model comparison
    prompt_runs = [r for r in runs]
    best_prompt_run = max(prompt_runs, key=lambda r: (r["mean_macro_f1"], r["mean_accuracy"]))
    best_prompt = best_prompt_run["prompt"]

    # 2. Model comparison using best_prompt across remaining models
    for j, model_name in enumerate(models, start=1):
        if model_name == primary_model:
            continue
        run_id = f"M{j}_{model_name.replace('.', '_')}"
        tagged_df, tag_summary = tag_reviews(
            df,
            caller=caller,
            prompt_version=best_prompt,
            model=model_name,
            text_col="review_text_clean",
            concurrency=concurrency,
            cache_db=cache_db,
            bypass_cache=bypass_cache,
        )
        tagged_path = out_dir / f"tagged_{run_id}.csv"
        tagged_df.to_csv(tagged_path, index=False)

        metrics = evaluate_predictions(tagged_df)
        plot_confusion_matrices(
            tagged_df,
            output_path=fig_dir / f"confusion_matrix_{run_id}.png",
            title_prefix=f"{model_name} ({best_prompt}): ",
        )
        runs.append(
            {
                "run_id": run_id,
                "model": model_name,
                "prompt": best_prompt,
                "avg_latency_ms": tag_summary["avg_latency_ms"],
                "cost_per_1k_usd": tag_summary["cost_per_1k_usd"],
                "notes": f"Model comparison on {best_prompt}",
                **metrics,
            }
        )
        tagged_outputs[run_id] = tagged_df

    best_overall = max(runs, key=lambda r: (r["mean_macro_f1"], r["mean_accuracy"]))
    best_df = tagged_outputs[best_overall["run_id"]]
    failures = extract_failure_analysis(best_df, max_cases=20)
    failures_path = out_dir / "failure_analysis.csv"
    failures.to_csv(failures_path, index=False)

    recommendation = build_recommendation(runs)
    write_experiment_log(
        runs=runs,
        log_path=experiment_log_path,
        failure_df=failures,
        recommendation=recommendation,
        is_mock=mock,
    )

    return {
        "runs": runs,
        "best_run": best_overall["run_id"],
        "failure_count": len(failures),
        "failure_csv": str(failures_path),
        "experiment_log": str(experiment_log_path),
        "recommendation": recommendation,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate review tagger predictions.")
    parser.add_argument(
        "--mode",
        choices=["single", "suite"],
        default="single",
        help="Evaluate a single tagged CSV or run full prompt+model suite.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/tagged_sample.csv"),
        help="Tagged CSV path for single mode, or labeled sample CSV for suite mode.",
    )
    parser.add_argument("--run-id", type=str, default="eval_run")
    parser.add_argument("--model", type=str, default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--prompt", type=str, default="v3")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--prompts", nargs="+", default=["v1", "v2", "v3"])
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--bypass-cache", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run offline dry-run suite.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for tagged/failure CSV outputs.",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="Directory for confusion matrix PNGs.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="Destination Markdown path for experiment log.",
    )
    args = parser.parse_args()

    if args.mode == "single":
        out_dir = args.out_dir or Path("data/processed")
        fig_dir = args.fig_dir or Path("docs/figures")
        record, failures, cm_path = run_single_eval(
            input_csv=args.input,
            run_id=args.run_id,
            model=args.model,
            prompt=args.prompt,
            fig_dir=fig_dir,
            out_dir=out_dir,
        )
        print(
            json.dumps(
                {
                    "run_id": record["run_id"],
                    "mean_accuracy": record["mean_accuracy"],
                    "mean_macro_f1": record["mean_macro_f1"],
                    "overall_exact_match": record["overall_exact_match"],
                    "per_field": {
                        k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]}
                        for k, v in record["per_field"].items()
                    },
                    "failures_extracted": len(failures),
                    "confusion_matrix_png": str(cm_path),
                },
                indent=2,
            )
        )
    else:
        labeled_csv = (
            args.input
            if args.input != Path("data/processed/tagged_sample.csv")
            else Path("data/labeled_sample.csv")
        )
        default_out = Path("data/processed/eval_mock") if args.mock else Path("data/processed")
        default_fig = Path("docs/figures/mock") if args.mock else Path("docs/figures")
        default_log = (
            Path("docs/experiment_log_mock.md")
            if args.mock
            else Path("docs/experiment_log.md")
        )
        summary = run_benchmark_suite(
            labeled_csv=labeled_csv,
            prompts=args.prompts,
            models=args.models,
            mock=args.mock,
            concurrency=args.concurrency,
            bypass_cache=args.bypass_cache,
            out_dir=args.out_dir or default_out,
            fig_dir=args.fig_dir or default_fig,
            experiment_log_path=args.log_path or default_log,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
