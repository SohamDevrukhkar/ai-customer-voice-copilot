"""Unit & smoke tests for Phase 6 Streamlit app (app.py)."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from app import (
    analyze_single_review,
    load_experiment_artifacts,
    load_weekly_payload,
    parse_markdown_table,
)


def test_parse_markdown_table_extracts_rows() -> None:
    md = (
        "| Run | Model | Prompt |\n"
        "|---|---|---|\n"
        "| P1 | gemini-2.5-flash | v1 |\n"
        "| P2 | gemini-2.5-flash | v2 |\n"
    )
    df = parse_markdown_table(md, "| Run | Model | Prompt |")
    assert len(df) == 2
    assert list(df["Prompt"]) == ["v1", "v2"]


def test_analyze_single_review_offline_escalation_and_ready() -> None:
    tag_safety, draft_safety, meta_safety = analyze_single_review(
        review_text="Caused burning sensation and red hives on my face!",
        product_name="Vitamin C Brightening Serum",
        prompt_version="v3",
        model="gemini-2.5-flash",
        use_live_api=False,
        api_key=None,
    )
    assert tag_safety.issue_type == "skin_reaction_or_safety"
    assert tag_safety.urgency == "high"
    assert draft_safety.status == "ESCALATE_TO_HUMAN"
    assert "Demo Sample Mode" in meta_safety["mode"]

    tag_ok, draft_ok, _ = analyze_single_review(
        review_text="Bottle leaked inside the cardboard box.",
        product_name="Gentle Oat Cleanser",
        prompt_version="v3",
        model="gemini-2.5-flash",
        use_live_api=False,
        api_key=None,
    )
    assert tag_ok.issue_type == "packaging"
    assert draft_ok.status == "READY"


def test_loaders_and_streamlit_app_renders_cleanly() -> None:
    weekly, _ = load_weekly_payload()
    assert weekly is not None
    art = load_experiment_artifacts()
    assert not art["runs_df"].empty
    assert len(art["figures"]) >= 1

    at = AppTest.from_file(str(Path("app.py")))
    at.run(timeout=20)
    assert not at.exception
    assert len(at.tabs) == 3

    # Exercise Tab 2 ("Try it live") interactive input & analyze button
    at.text_area[0].set_value("Dropper arrived cracked and leaking inside the box.").run(timeout=20)
    at.button[0].click().run(timeout=20)
    assert not at.exception
    assert any("READY TO SEND" in s.value for s in at.success)
