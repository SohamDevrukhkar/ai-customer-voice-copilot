# Experiment Log

Track every prompt version and model evaluation run against `data/labeled_sample.csv` (200 hand-labelled rows).

> **Offline Dry-Run Output (`--mock`)** — verifies pipeline wiring only; run with a live `GEMINI_API_KEY` for real model metrics.
| Run | Model | Prompt | Accuracy | Macro F1 | Avg latency | Cost / 1k reviews | Notes |
|---|---|---|---|---|---|---|---|
| P1_v1 | gemini-2.5-flash | v1 | 88.7% | 0.877 | 2.9 ms | $0.0207 | Prompt v1 ablation (200/200 valid) |
| P2_v2 | gemini-2.5-flash | v2 | 88.7% | 0.877 | 2.9 ms | $0.0537 | Prompt v2 ablation (200/200 valid) |
| P3_v3 | gemini-2.5-flash | v3 | 88.7% | 0.877 | 2.9 ms | $0.0702 | Prompt v3 ablation (200/200 valid) |
| M1_gemini-2_5-flash-lite | gemini-2.5-flash-lite | v1 | 88.7% | 0.877 | 2.9 ms | $0.0158 | Model comparison on v1 |
| M3_gemini-2_5-pro | gemini-2.5-pro | v1 | 88.7% | 0.877 | 3.0 ms | $0.3064 | Model comparison on v1 |

## Per-Field Breakdown

| Run | issue_type Acc / F1 | sentiment Acc / F1 | urgency Acc / F1 | Exact Match (all 3) |
|---|---|---|---|---|
| P1_v1 | 98.5% / 0.990 | 82.0% / 0.777 | 85.5% / 0.865 | 79.0% |
| P2_v2 | 98.5% / 0.990 | 82.0% / 0.777 | 85.5% / 0.865 | 79.0% |
| P3_v3 | 98.5% / 0.990 | 82.0% / 0.777 | 85.5% / 0.865 | 79.0% |
| M1_gemini-2_5-flash-lite | 98.5% / 0.990 | 82.0% / 0.777 | 85.5% / 0.865 | 79.0% |
| M3_gemini-2_5-pro | 98.5% / 0.990 | 82.0% / 0.777 | 85.5% / 0.865 | 79.0% |

## Model Comparison Recommendation

1. Quality leader: `gemini-2.5-flash-lite` (v1) achieved 88.7% mean accuracy / 0.877 macro-F1 at $0.0158 per 1k reviews.
2. Cost leader: `gemini-2.5-flash-lite` (v1) ran at $0.0158 per 1k reviews with 0.877 macro-F1.
3. Recommendation: Use `gemini-2.5-flash-lite` with prompt `v1` as the default production-candidate tier for the best accuracy-to-cost tradeoff, and escalate only high-uncertainty edge cases.

## Failure Analysis (20 Sampled Wrong Predictions)

Category breakdown: `{"mixed_sentiment": 15, "hinglish": 3, "urgency_calibration": 2}`

| Review ID | Rating | Failure Category | Mismatched | Ground Truth | Prediction | Text |
|---|---|---|---|---|---|---|
| REV-12220 | 3 | mixed_sentiment | sentiment | `product_quality | neutral | low` | `product_quality | negative | low` | Expected way better from AuraDew Botanics after 10 days. Used it consistently for 10 days ... |
| REV-11552 | 3 | mixed_sentiment | sentiment, urgency | `product_quality | neutral | medium` | `product_quality | negative | low` | First time ordering from this brand and had a rough experience. The serum arrived dark ora... |
| REV-11293 | 4 | mixed_sentiment | sentiment, urgency | `delivery | neutral | low` | `delivery | negative | medium` | Bought this on a dermatologist friend's recommendation. Delivery partner left the parcel o... |
| REV-10410 | 2 | mixed_sentiment | sentiment | `pricing | negative | low` | `pricing | neutral | low` | Very disappointed with my order for combination skin. The bottle is tiny for the price—run... |
| REV-11570 | 4 | mixed_sentiment | sentiment, urgency | `delivery | neutral | low` | `delivery | negative | medium` | Results are decent so far, though shipping took a week with zero tracking updates from the... |
| REV-11848 | 3 | mixed_sentiment | sentiment, urgency | `delivery | neutral | low` | `delivery | negative | medium` | Not worth the hype at all. Delivery partner left the parcel outside in the rain without ri... |
| REV-11584 | 3 | mixed_sentiment | sentiment, urgency | `packaging | neutral | low` | `packaging | negative | medium` | Writing this after giving it two weeks. Outer carton was crushed and tamper seal was broke... |
| REV-12076 | 3 | mixed_sentiment | sentiment | `product_quality | neutral | low` | `product_quality | negative | low` | Honestly frustrated with how this turned out. Pills badly under moisturiser and leaves cha... |
| REV-11859 | 3 | mixed_sentiment | sentiment, urgency | `packaging | neutral | low` | `packaging | negative | medium` | Honestly frustrated with how this turned out. The glass dropper arrived chipped and won't ... |
| REV-11101 | 3 | mixed_sentiment | sentiment, urgency | `delivery | neutral | low` | `delivery | negative | medium` | I actually like how it absorbs, just wish shipping took 3 days with zero tracking updates ... |
| REV-12673 | 2 | urgency_calibration | urgency | `product_quality | negative | medium` | `product_quality | negative | low` | Very disappointed with my order for combination skin. Cream separated into oil and grainy ... |
| REV-12625 | 1 | hinglish | issue_type, sentiment, urgency | `packaging | negative | medium` | `none | positive | low` | Packaging bilkul bakwas thi, half serum box mein hi gir gaya transit mein after three week... |
| REV-10755 | 3 | mixed_sentiment | sentiment | `product_quality | neutral | low` | `product_quality | negative | low` | First time ordering from this brand and had a rough experience. Consistency is super water... |
| REV-11150 | 1 | urgency_calibration | urgency | `product_quality | negative | medium` | `product_quality | negative | low` | First time ordering from this brand and had a rough experience. Cream separated into oil a... |
| REV-11019 | 3 | mixed_sentiment | sentiment | `product_quality | neutral | low` | `product_quality | negative | low` | Not worth the hype at all. Consistency is super watery compared to my previous bottle. Qua... |
| REV-10500 | 3 | mixed_sentiment | sentiment | `product_quality | neutral | low` | `product_quality | negative | low` | Expected way better from AuraDew Botanics after 10 days. Pills badly under moisturiser and... |
| REV-12164 | 3 | mixed_sentiment | sentiment, urgency | `packaging | neutral | low` | `packaging | negative | medium` | First time ordering from this brand and had a rough experience. Half the bottle leaked int... |
| REV-11070 | 3 | mixed_sentiment | sentiment | `product_quality | neutral | low` | `product_quality | negative | low` | Expected way better from AuraDew Botanics after two weeks. Pills badly under moisturiser a... |
| REV-11565 | 2 | hinglish | issue_type, sentiment, urgency | `packaging | negative | medium` | `none | positive | low` | Packaging bilkul bakwas thi, half serum box mein hi gir gaya transit mein after 10 days.... |
| REV-12927 | 3 | hinglish | issue_type, sentiment, urgency | `packaging | negative | medium` | `none | positive | low` | Packaging bilkul bakwas thi, half serum box mein hi gir gaya transit mein after a full mon... |
