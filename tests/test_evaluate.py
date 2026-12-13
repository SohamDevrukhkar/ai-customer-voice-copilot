"""Unit tests for Phase 3 evaluation pipeline (src/evaluate.py)."""

from pathlib import Path
import pandas as pd

from src.evaluate import (
    build_recommendation,
    categorize_failure,
    evaluate_predictions,
    extract_failure_analysis,
    plot_confusion_matrices,
    run_benchmark_suite,
    write_experiment_log,
)


def _sample_eval_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "review_id": "R1",
                "rating": 5,
                "review_text_clean": "Leaves skin super soft and glowing.",
                "review_text_lower": "leaves skin super soft and glowing.",
                "issue_type": "none",
                "sentiment": "positive",
                "urgency": "low",
                "pred_issue_type": "none",
                "pred_sentiment": "positive",
                "pred_urgency": "low",
            },
            {
                "review_id": "R2",
                "rating": 1,
                "review_text_clean": "Oh great, another broken dropper—just what I wanted!",
                "review_text_lower": "oh great, another broken dropper—just what i wanted!",
                "issue_type": "packaging",
                "sentiment": "negative",
                "urgency": "medium",
                "pred_issue_type": "none",
                "pred_sentiment": "positive",
                "pred_urgency": "low",
            },
            {
                "review_id": "R3",
                "rating": 3,
                "review_text_clean": "Serum acha hai par delivery bahut slow thi.",
                "review_text_lower": "serum acha hai par delivery bahut slow thi.",
                "issue_type": "delivery",
                "sentiment": "neutral",
                "urgency": "medium",
                "pred_issue_type": "delivery",
                "pred_sentiment": "negative",
                "pred_urgency": "medium",
            },
            {
                "review_id": "R4",
                "rating": 2,
                "review_text_clean": "Bottle leaked into the box.",
                "review_text_lower": "bottle leaked into the box.",
                "issue_type": "packaging",
                "sentiment": "negative",
                "urgency": "medium",
                "pred_issue_type": "packaging",
                "pred_sentiment": "negative",
                "pred_urgency": "low",
            },
        ]
    )


def test_evaluate_predictions_metrics_and_exact_match() -> None:
    df = _sample_eval_df()
    res = evaluate_predictions(df)
    assert res["n_rows"] == 4
    assert res["overall_exact_match"] == 0.25  # only R1 matches all 3
    assert res["per_field"]["urgency"]["accuracy"] == 0.5
    assert 0.0 <= res["mean_macro_f1"] <= 1.0


def test_plot_confusion_matrices_creates_png(tmp_path: Path) -> None:
    df = _sample_eval_df()
    out = plot_confusion_matrices(df, tmp_path / "cm.png", title_prefix="Test: ")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_extract_failure_analysis_categorizes_causes() -> None:
    df = _sample_eval_df()
    failures = extract_failure_analysis(df, max_cases=15)
    assert len(failures) == 3
    cats = dict(zip(failures["review_id"], failures["failure_category"]))
    assert cats["R2"] == "sarcasm"
    assert cats["R3"] == "hinglish"
    assert cats["R4"] == "urgency_calibration"


def test_experiment_log_and_recommendation_format(tmp_path: Path) -> None:
    df = _sample_eval_df()
    metrics = evaluate_predictions(df)
    runs = [
        {
            "run_id": "P1_v1",
            "model": "gemini-2.5-flash-lite",
            "prompt": "v1",
            "avg_latency_ms": 180.0,
            "cost_per_1k_usd": 0.03,
            "notes": "Baseline",
            **metrics,
        },
        {
            "run_id": "P3_v3",
            "model": "gemini-2.5-flash",
            "prompt": "v3",
            "avg_latency_ms": 240.0,
            "cost_per_1k_usd": 0.08,
            "notes": "Few-shot",
            **metrics,
        },
    ]
    rec = build_recommendation(runs)
    assert len(rec.splitlines()) == 3

    log_path = tmp_path / "experiment_log.md"
    write_experiment_log(
        runs=runs,
        log_path=log_path,
        failure_df=extract_failure_analysis(df),
        recommendation=rec,
    )
    text = log_path.read_text(encoding="utf-8")
    assert "| Run | Model | Prompt | Accuracy | Macro F1 | Avg latency | Cost / 1k reviews | Notes |" in text
    assert "## Failure Analysis" in text
    assert "## Model Comparison Recommendation" in text


def test_benchmark_suite_mock_end_to_end(tmp_path: Path) -> None:
    subset_csv = tmp_path / "sample_30.csv"
    pd.read_csv("data/labeled_sample.csv").head(30).to_csv(subset_csv, index=False)

    summary = run_benchmark_suite(
        labeled_csv=subset_csv,
        prompts=["v1", "v2", "v3"],
        models=["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
        mock=True,
        out_dir=tmp_path / "out",
        fig_dir=tmp_path / "figs",
        experiment_log_path=tmp_path / "experiment_log.md",
    )
    assert len(summary["runs"]) == 5  # 3 prompts on primary + 2 other models on best prompt
    assert (tmp_path / "experiment_log.md").exists()
    assert (tmp_path / "out" / "failure_analysis.csv").exists()
    assert (tmp_path / "figs" / "confusion_matrix_P1_v1.png").exists()

