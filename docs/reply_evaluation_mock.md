# Reply Drafter Evaluation (30 Reviews)

> **Offline Dry-Run (`--mock`)** — verifies grounded reply rules, escalation guardrail, and rubric scoring; run without `--mock` using `GEMINI_API_KEY` for live Gemini evaluation.
- **Reviews evaluated:** 30
- **Escalations triggered (`ESCALATE_TO_HUMAN`):** 5 / 30 (16.7%)

## Rubric Averages (1–5 Scale)

| Dimension | Human Reviewer Avg | LLM Judge Avg | Delta (Human - Judge) |
|---|---|---|---|
| correctness | 4.87 | 5.00 | -0.13 |
| tone | 4.97 | 5.00 | -0.03 |
| policy_compliance | 5.00 | 5.00 | +0.00 |

## Human vs LLM Judge Disagreements (4 cases)

| Review ID | Issue | Disagreed Dimensions | Human Note | Judge Rationale |
|---|---|---|---|---|
| REV-12625 | packaging | correctness, tone | Accurate policy handling, though human reviewer would acknowledge Hinglish/sarcasm nuance more naturally. | Grounded in policy, appropriate escalation state, and concise brand-safe tone. |
| REV-12387 | pricing | correctness | Policy compliant; human reviewer notes mentioning 30-day return for an already-used item may feel slightly off-topic for pricing gripes. | Grounded in policy, appropriate escalation state, and concise brand-safe tone. |
| REV-10780 | pricing | correctness | Policy compliant; human reviewer notes mentioning 30-day return for an already-used item may feel slightly off-topic for pricing gripes. | Grounded in policy, appropriate escalation state, and concise brand-safe tone. |
| REV-10466 | pricing | correctness | Policy compliant; human reviewer notes mentioning 30-day return for an already-used item may feel slightly off-topic for pricing gripes. | Grounded in policy, appropriate escalation state, and concise brand-safe tone. |
