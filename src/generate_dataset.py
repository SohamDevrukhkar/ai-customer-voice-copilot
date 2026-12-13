"""Generate a realistic messy D2C skincare reviews dataset in data/raw/.

Creates ~3,250 raw rows (including realistic duplicates, null/blank texts,
HTML entities/tags, emojis, mixed reviews, sarcasm, Hinglish, and varied
dates across 90 days) for Phase 1 cleaning, EDA, and ground-truth sampling.
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PRODUCTS = [
    "Vitamin C Brightening Serum",
    "Niacinamide Barrier Cream",
    "Gentle Oat Cleanser",
    "Mineral SPF 50 Dew Drops",
    "Salicylic Acid Clearing Toner",
    "Rosehip Night Recovery Oil",
]

SKIN_TYPES = [
    "oily acne-prone skin",
    "dry sensitive skin",
    "combination skin",
    "dehydrated skin",
    "rosacea-prone skin",
    "normal skin",
]

TIMEFRAMES = [
    "3 days",
    "a week",
    "10 days",
    "two weeks",
    "three weeks",
    "a full month",
]

OPENERS_POS = [
    "Really happy with this for my {skin}.",
    "Honestly surprised how well it works after {time}.",
    "Third bottle already and still loving it.",
    "Bought this on a dermatologist friend's recommendation.",
    "Using it every morning and night for {time} now.",
    "Super gentle on my {skin}.",
    "Ordered during the weekend sale and glad I did.",
]

OPENERS_NEG = [
    "Very disappointed with my order for {skin}.",
    "Expected way better from AuraDew Botanics after {time}.",
    "Not worth the hype at all.",
    "Writing this after giving it {time}.",
    "First time ordering from this brand and had a rough experience.",
    "Honestly frustrated with how this turned out.",
]

OPENERS_MIXED = [
    "Love the formula on my {skin}, but",
    "The product feels great after {time}, however",
    "Good texture overall, except",
    "Results are decent so far, though",
    "I actually like how it absorbs, just wish",
]

CLOSERS_POS = [
    "Will definitely repurchase.",
    "Already recommended it to my sister.",
    "Fits easily into my daily routine.",
    "No regrets at all.",
    "Hands down my favourite step now.",
]

CLOSERS_NEG = [
    "Pretty let down overall.",
    "Won't be buying this batch again.",
    "Expected much better quality control.",
    "Hope the team looks into this.",
]

SCENARIOS = [
    # Pure praise -> issue_type: none, sentiment: positive, urgency: low
    {
        "weight": 34,
        "ratings": [4, 5, 5, 5],
        "titles": [
            "Holy grail skincare!",
            "Visible glow quickly",
            "Gentle and effective",
            "Worth every penny",
            "My skin barrier loves this",
        ],
        "bodies": [
            "{open} Leaves my {skin} plump and hydrated without feeling greasy. {close} ✨💧",
            "{open} Calmed down my redness within {time} and layers smoothly under sunscreen. {close}",
            "{open} No fragrance irritation at all, absorbs super fast and makes skin soft! 😍 {close}",
            "{open} Skin looks brighter and smoother already after {time}. {close}",
            "{open} Texture is lightweight, non-sticky, and gave me an even tone. 👍",
        ],
    },
    # Product quality -> issue_type: product_quality
    {
        "weight": 15,
        "ratings": [1, 2, 2, 3],
        "titles": [
            "Formula feels off",
            "Oxidised quickly",
            "Too watery and separated",
            "Did nothing for my skin",
            "Weird smell and pilling",
        ],
        "bodies": [
            "{open} The serum arrived dark orange and smells metallic, looks already oxidised. {close}",
            "{open} Pills badly under moisturiser and leaves chalky streaks on my {skin}. {close}",
            "{open} Consistency is super watery compared to my previous bottle. Quality dropped.",
            "{open} Used it consistently for {time} with zero difference in dark spots or texture. {close}",
            "{open} Cream separated into oil and grainy clumps inside the jar right out of the box.",
        ],
    },
    # Packaging -> issue_type: packaging
    {
        "weight": 11,
        "ratings": [1, 2, 3, 3],
        "titles": [
            "Leaked inside the box",
            "Broken dropper",
            "Pump stopped working",
            "Messy packaging",
            "Cap was cracked",
        ],
        "bodies": [
            "{open} Half the bottle leaked into the cardboard box because the cap wasn't sealed. 📦💔",
            "{open} The glass dropper arrived chipped and won't suction any product cleanly. {close}",
            "{open} Pump jammed after just {time} of use, cannot get product out of the bottle.",
            "{open} Outer carton was crushed and tamper seal was broken on arrival. {close}",
            "{mix} the bottle pump leaks around the neck every single time I travel with it.",
        ],
    },
    # Delivery -> issue_type: delivery
    {
        "weight": 12,
        "ratings": [1, 2, 3, 4],
        "titles": [
            "Took way too long to arrive",
            "Delayed shipping",
            "Courier marked delivered early",
            "Wrong item delivered",
            "Slow dispatch",
        ],
        "bodies": [
            "{open} Order sat in 'label created' status for 6 days and arrived nearly two weeks late. {close}",
            "{open} Delivery partner left the parcel outside in the rain without ringing the bell.",
            "{open} Received the cleanser instead of the sunscreen I ordered. Need the right item sent.",
            "{mix} shipping took {time} with zero tracking updates from the courier.",
            "{open} Courier delayed twice and tracking link stayed stuck for five days. 😡",
        ],
    },
    # Pricing -> issue_type: pricing
    {
        "weight": 7,
        "ratings": [2, 3, 3, 4],
        "titles": [
            "Too pricey for 15ml",
            "Tiny bottle for the cost",
            "Overpriced",
            "Good but expensive",
        ],
        "bodies": [
            "{open} The bottle is tiny for the price—runs out in barely {time}. {close}",
            "{mix} it is way too expensive compared to similar serums for {skin}.",
            "{open} Good hydration, but paying this much for 20ml feels steep without bundle discounts.",
            "{mix} the price jumped recently and the tube feels half empty for the cost.",
        ],
    },
    # Customer service -> issue_type: customer_service
    {
        "weight": 7,
        "ratings": [1, 1, 2, 5],
        "titles": [
            "No reply from support",
            "Refund stuck for weeks",
            "Unhelpful support chat",
            "Support resolved it fast!",
        ],
        "bodies": [
            "{open} Emailed support three times about my missing item and only got bot replies. {close}",
            "{open} Returned the unopened jar {time} ago and still waiting on customer care for my refund.",
            "{open} Support agent closed my ticket without answering whether my order was cancelled.",
            "My bottle arrived damaged for my {skin} kit, but support replied in 2 hours and shipped a free replacement! 🙌",
        ],
    },
    # Skin reaction or safety -> issue_type: skin_reaction_or_safety, urgency: high
    {
        "weight": 6,
        "ratings": [1, 1, 1, 2],
        "titles": [
            "Caused burning and rash!",
            "Severe redness and breakouts",
            "Allergic reaction around eyes",
            "Stung my face badly",
        ],
        "bodies": [
            "{open} Immediate burning sensation and red itchy hives on my {skin} within 10 minutes. ⚠️",
            "{open} Broke out in painful cystic bumps and peeling skin after {time}.",
            "{open} Caused swelling around my eyelids and stinging—had to wash off and see a doctor.",
            "{open} My cheeks flushed bright red and felt hot right after applying. Unsafe!",
        ],
    },
    # Refund demand / legal threat / high urgency
    {
        "weight": 4,
        "ratings": [1, 1, 1],
        "titles": [
            "Want full refund NOW",
            "Total scam, filing complaint",
            "Refund immediately",
        ],
        "bodies": [
            "Package never arrived after {time} and support stopped replying. Refund my full amount immediately or I will dispute the charge.",
            "Bottle arrived shattered with glass inside. I demand an immediate refund or I am escalating to the consumer forum.",
            "Charged twice on my card and zero response from your team after {time}. Issue a refund today before I take legal action.",
        ],
    },
    # Sarcasm, Hinglish, and ambiguous/other edge cases
    {
        "weight": 4,
        "ratings": [1, 2, 3, 4],
        "titles": [
            "Oh wonderful experience...",
            "Bottle leak ho gayi",
            "Okayish",
            "Gift wrap missing",
        ],
        "bodies": [
            "Oh great, another leaking pump on my {skin} kit—just what I wanted to pay full price for! 🙄",
            "Serum acha hai for {skin} par delivery bahut slow thi, {time} lag gaye aane mein.",
            "Packaging bilkul bakwas thi, half serum box mein hi gir gaya transit mein after {time}.",
            "Ordered as a birthday gift and the promo sample and gift note I selected were missing.",
            "Works fine I guess on {skin} after {time}, nothing magical and nothing terrible either.",
        ],
    },
]

HTML_ARTIFACTS = [
    lambda s: s.replace(". ", ".<br/> "),
    lambda s: f"<p>{s}</p>",
    lambda s: s.replace(" and ", " &amp; "),
    lambda s: s.replace("'", "&#39;"),
    lambda s: f"  {s}   \n",
]


def _pick_scenario(rng: random.Random) -> dict:
    weights = [s["weight"] for s in SCENARIOS]
    return rng.choices(SCENARIOS, weights=weights, k=1)[0]


def generate_raw_dataset(
    output_path: Path,
    target_clean_rows: int = 3100,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic messy raw dataset and save it as CSV."""
    rng = random.Random(seed)
    end_date = date(2026, 12, 12)
    start_date = end_date - timedelta(days=89)

    rows = []
    for idx in range(1, target_clean_rows + 1):
        scenario = _pick_scenario(rng)
        rating = rng.choice(scenario["ratings"])
        product = rng.choice(PRODUCTS)
        title = rng.choice(scenario["titles"])
        body_tpl = rng.choice(scenario["bodies"])

        skin = rng.choice(SKIN_TYPES)
        timeframe = rng.choice(TIMEFRAMES)
        open_raw = rng.choice(OPENERS_POS) if rating >= 4 else rng.choice(OPENERS_NEG)
        open_phrase = open_raw.format(skin=skin, time=timeframe)
        mix_phrase = rng.choice(OPENERS_MIXED).format(skin=skin, time=timeframe)
        close_phrase = rng.choice(CLOSERS_POS) if rating >= 4 else rng.choice(CLOSERS_NEG)

        body = body_tpl.format(
            open=open_phrase,
            mix=mix_phrase,
            close=close_phrase,
            skin=skin,
            time=timeframe,
        )

        # Inject occasional messy HTML/whitespace noise (~25% of rows)
        if rng.random() < 0.25:
            body = rng.choice(HTML_ARTIFACTS)(body)

        # Realistic date distribution with a recent-week activity bump
        day_offset = rng.randint(0, 89)
        if rng.random() < 0.14:
            day_offset = rng.randint(83, 89)
        review_date = start_date + timedelta(days=day_offset)

        date_str = (
            review_date.strftime("%Y-%m-%d")
            if rng.random() < 0.88
            else review_date.strftime("%d/%m/%Y")
        )

        rows.append(
            {
                "review_id": f"REV-{10000 + idx}",
                "product_name": product,
                "rating": rating,
                "review_title": title,
                "review_text": body,
                "date": date_str,
                "verified_purchase": rng.random() < 0.87,
            }
        )

    # Inject 90 exact duplicate rows and 60 null/blank review rows
    duplicates = rng.sample(rows, k=90)
    rows.extend(dict(d) for d in duplicates)

    for j in range(60):
        rows.append(
            {
                "review_id": f"REV-{20000 + j}",
                "product_name": rng.choice(PRODUCTS),
                "rating": rng.choice([1, 3, 5]),
                "review_title": "" if j % 2 == 0 else "No comment",
                "review_text": None if j % 3 == 0 else ("   " if j % 3 == 1 else ""),
                "date": (start_date + timedelta(days=rng.randint(0, 89))).strftime("%Y-%m-%d"),
                "verified_purchase": True,
            }
        )

    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw D2C skincare reviews CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/skincare_reviews_raw.csv"),
        help="Destination path for the raw CSV.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=3100,
        help="Base number of non-null reviews before injecting duplicates/nulls.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = generate_raw_dataset(args.output, target_clean_rows=args.rows, seed=args.seed)
    print(f"Generated {len(df)} raw rows -> {args.output}")


if __name__ == "__main__":
    main()
