# AI Customer Voice Copilot

> **Scope Note:** This is a **prototype evaluated on a 200-row hand-labelled sample** using synthetic/public-style D2C skincare review data (no real customer PII).

An end-to-end AI copilot for D2C skincare customer feedback triage, policy-grounded reply drafting, weekly executive reporting, and interactive inspection in Streamlit.

---

## 1. The Problem

Growing D2C skincare brands receive hundreds of daily product reviews and support tickets spanning packaging leaks, delivery delays, pricing feedback, Hinglish/mixed-sentiment comments, and urgent adverse skin reactions. Manual triage is slow and inconsistent, while naive LLM auto-responders risk hallucinating refund policies or mishandling safety and legal escalations.

This copilot solves four workflows end-to-end:
1. **Structured Triage (`src/tagger.py`):** Classifies every review into a strict Pydantic schema (`issue_type`, `sentiment`, `urgency`, `summary`) with retry-on-parse-failure, SQLite disk caching, async rate-limit backoff, and token/cost telemetry.
2. **Rigorous Evaluation (`src/evaluate.py`):** Benchmarks prompt versions (`v1`–`v3`) and Gemini models against a 200-row hand-labelled ground truth (`data/labeled_sample.csv`) with confusion matrices and error categorization.
3. **Policy-Grounded Reply Drafting (`src/reply_drafter.py`):** Grounds customer replies directly in a 1-page brand policy (`docs/faq_policy.md`) and deterministically triggers `ESCALATE_TO_HUMAN` on high-urgency or out-of-policy cases.
4. **Automated Weekly Insights (`src/report.py`):** Aggregates 7-day trends vs. the prior week, generates a 5-bullet executive digest with suggested actions, and dispatches via Slack or email on a GitHub Actions / n8n schedule.

---

## 2. Architecture

```mermaid
flowchart LR
    A["Raw Reviews CSV<br/>(data/raw/)"] --> B["clean.py<br/>Dedup, Strip HTML/Emojis, Date & Length"]
    B --> C["Reviews Clean CSV<br/>(3,086 rows)"]
    C --> D["tagger.py<br/>Prompts v1/v2/v3 + Gemini + SQLite Cache"]
    D --> E["evaluate.py<br/>200-Row Ground Truth, F1, Confusion Matrix"]
    D --> F["reply_drafter.py<br/>Full 1-Page faq_policy.md + Escalation Guardrail"]
    D --> G["report.py<br/>7d vs Prior 7d + 5-Bullet Actions"]
    G --> H["GitHub Actions / n8n<br/>Slack Webhook or SMTP Email"]
    E --> I["app.py (Streamlit)<br/>Insights | Try It Live | Experiments"]
    F --> I
    G --> I
```

---

## 3. Setup Steps

### Local Setup

```bash
# 1. Clone and enter project directory
git clone <your-repo-url>
cd "AI Customer Voice Copilot"

# 2. Install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure API keys (never commit .env)
cp .env.example .env
# Add GEMINI_API_KEY=... in .env
```

### Run the Pipeline

```bash
# Phase 1: Generate / clean raw dataset
python3 -m src.generate_dataset
python3 -m src.clean

# Phase 2 & 3: Run live Gemini prompt ablation (v1, v2, v3) & model comparison
python3 -m src.evaluate --mode suite
# (Or run offline dry-run verification without an API key: python3 -m src.evaluate --mode suite --mock)

# Phase 4: Evaluate reply drafter on 30 stratified reviews
python3 -m src.reply_drafter --eval-30
# (Offline dry-run: python3 -m src.reply_drafter --eval-30 --mock)

# Phase 5: Generate weekly executive digest (add --send-slack / --send-email if configured)
python3 -m src.report
# (Offline dry-run: python3 -m src.report --mock)

# Phase 6: Launch Streamlit demo app
streamlit run app.py

# Run automated test suite
pytest -v
```

### Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (verify `.env` and `.streamlit/secrets.toml` are gitignored).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
4. Built-in cost protection: `app.py` enforces a **10 live API calls per session cap**, a **1,000-character review limit**, SQLite disk caching, and automatic **Offline Demo Mode** fallback when no key is present.

---

## 4. Results Summary

### Tagging Pipeline Verification (200-Row Ground Truth)

- Live Gemini prompt ablation (`v1` → `v2` → `v3`) and model comparison (`gemini-2.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`) write directly to [docs/experiment_log.md](docs/experiment_log.md) when executed with a live `GEMINI_API_KEY` (`python3 -m src.evaluate --mode suite`).
- Offline `--mock` pipeline verification ([docs/experiment_log_mock.md](docs/experiment_log_mock.md)) exercised all 5 benchmark runs end-to-end across 200 rows (`issue_type` `98.5%` acc / `0.990` F1, `sentiment` `82.0%` acc / `0.777` F1, `urgency` `85.5%` acc / `0.865` F1, `79.0%` 3-field exact match) using the deterministic heuristic caller (`MockTaggerCaller`), confirming telemetry, confusion matrices, and failure extraction.

### Reply Drafter Rubric Verification (30 Reviews, 1–5 Scale)

- Offline `--mock` 30-review evaluation ([docs/reply_evaluation_mock.md](docs/reply_evaluation_mock.md)): `5 / 30` (`16.7%`) escalated to human (`ESCALATE_TO_HUMAN`); LLM judge avg `5.00` (`correctness`), `5.00` (`tone`), `5.00` (`policy_compliance`) vs. reference human avg `4.87`, `4.97`, `5.00` (`4` disagreement cases surfaced).

---

## 5. Key Learnings

1. **No RAG needed for a 1-page policy:** `docs/faq_policy.md` is ~500 words (~700 tokens), so embedding the entire policy in the reply prompt eliminates retrieval misses and chunking bugs while keeping latency and cost tiny.
2. **Code-level safety guardrails beat prompt-only rules:** Even with strict prompt instructions, deterministic post-validation (`enforce_escalation_guardrail`) ensures `urgency == "high"` or `skin_reaction_or_safety` can never emit an unescalated reply.
3. **Prompt iteration targets specific failure modes:** Moving from `v1` (label list) to `v2` (definitions + Hinglish/sarcasm/mixed-review rules) and `v3` (few-shot confusing cases) directly addresses real customer phrasing edge cases.
4. **Disk caching + parse retries pay off immediately:** Keying an SQLite cache by `(caller_mode, model, prompt_version, prompt_hash, review_text)` guarantees zero duplicate API spend during iterative evaluation, while a 1-retry schema repair catches transient JSON formatting glitches.
5. **Test date parsing edge cases:** Setting `dayfirst=True` globally in `pandas.to_datetime(..., format="mixed")` misparsed ISO `"2026-12-01"` as January 12; parsing ISO `%Y-%m-%d` strictly before `DD/MM/YYYY` fallback prevented silent weekly aggregation bugs.

---

## 6. Failure Analysis Summary

Running `extract_failure_analysis` on wrong predictions highlights four recurring error categories:
- **Mixed Sentiment vs. Star Rating (`mixed_sentiment`):** 3-star or 4-star reviews combining product praise with a delivery or packaging complaint split between `neutral` and `negative` sentiment.
- **Hinglish Transliteration (`hinglish`):** Code-switched complaints (e.g., *"Packaging bilkul bakwas thi, half serum box mein hi gir gaya"*) require explicit multilingual rules and few-shot examples.
- **Sarcasm (`sarcasm`):** Surface positive words (*"Oh great, another leaking pump"*) invert true sentiment without explicit sarcasm cues.
- **Urgency Calibration (`urgency_calibration`):** Distinguishing `low` vs. `medium` severity on non-safety product quality complaints (e.g., oxidised/separated cream vs. mild pilling).

---

## 7. Limitations

- **Prototype Scope:** Evaluated on a **200-row hand-labelled sample** derived from a **3,086-row synthetic/public-style D2C skincare dataset** rather than live production tickets.
- **Simulated Calendar Window:** Weekly comparisons in `report.py` default to the dataset's latest 7-day window (`2026-12-06` to `2026-12-12`) unless `--as-of` is passed.
- **Single-Turn Context:** Replies are drafted from a single review without live order-management lookup (Order ID, shipment tracking status, or prior ticket history).

---

## 8. What I'd Do Next

1. **Human Review Queue & Active Learning:** Route low-confidence or `ESCALATE_TO_HUMAN` items into a lightweight review UI and feed corrected labels back into `labeled_sample.csv`.
2. **CRM / Helpdesk Integration:** Connect Shopify/Zendesk webhooks so `reply_drafter.py` pulls real order age, SKU batch, and delivery status before drafting.
3. **PII Redaction & Guardrails:** Strip phone numbers, emails, and addresses prior to external LLM API calls.
4. **Production Monitoring:** Track weekly schema-failure rate, escalation rate drift, and human edit distance on drafted replies.

---

## 9. Demo Recording

Launch the app locally (`streamlit run app.py`) and record a 60-second walkthrough across the **Insights**, **Try it live**, and **Experiments** tabs, saving it as `docs/demo.gif`:

```markdown
![AI Customer Voice Copilot Demo](docs/demo.gif)
```
