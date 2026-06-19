import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

# ── Review templates ────────────────────────────────────────

POSITIVE = [
    "This was absolutely fantastic! I loved every minute of it.",
    "One of the best experiences I've ever had. Highly recommend!",
    "Brilliant storytelling and amazing performances throughout.",
    "Exceeded all my expectations. A true masterpiece.",
    "I was blown away by the quality. Will definitely come back.",
    "Outstanding work. Every detail was perfect.",
    "This is exactly what I was looking for. So happy with it!",
    "Incredible experience from start to finish. 10/10.",
    "The best I've seen in years. Absolutely wonderful.",
    "Superb quality and great value. Couldn't be happier!",
    "Loved it! Such a refreshing and enjoyable experience.",
    "Genuinely impressed. Far better than I expected.",
    "A delightful experience. Will recommend to all my friends.",
    "Exceptional quality. Really stands out from the rest.",
    "Just perfect. Everything worked exactly as hoped.",
    "So good! Made me feel happy and inspired.",
    "Wonderful in every way. A real treat.",
    "Amazingly well done. Top notch all the way.",
    "This made my day! Absolutely worth every penny.",
    "Gorgeous, thoughtful, and deeply enjoyable.",
]

NEGATIVE = [
    "Terrible experience. Completely disappointed.",
    "This was a waste of time and money. Avoid at all costs.",
    "Awful quality. Broke after just one use.",
    "Horrible. Nothing like what was advertised.",
    "The worst I have ever seen. Deeply unimpressed.",
    "Completely useless. Didn't work at all.",
    "Very poor quality. Not worth it.",
    "Disgraceful service. Will never return.",
    "Absolutely dreadful. Save your money.",
    "Disappointing in every way. Expected so much more.",
    "Boring, predictable, and poorly made.",
    "Frustrating experience. Gave up halfway through.",
    "Does not work as described. Total waste.",
    "Cheap and nasty. Fell apart immediately.",
    "Shocking quality for the price. Very unhappy.",
    "Nothing redeeming about this at all.",
    "Poorly designed and difficult to use.",
    "The experience was miserable from start to finish.",
    "Would not recommend to anyone. Very bad.",
    "Regret this purchase. Extremely dissatisfied.",
]

NEUTRAL = [
    "It was okay. Nothing special but did the job.",
    "Average experience. Some good parts, some bad.",
    "Decent enough but probably won't return.",
    "It works as expected. No complaints but nothing impressive.",
    "Fairly standard. Meets basic requirements.",
    "Not bad, not great. Somewhere in the middle.",
    "Had its moments but overall pretty forgettable.",
    "Reasonable quality for the price.",
    "Some things were good, others less so.",
    "It does what it says. Nothing more.",
    "Middle of the road. You could do better or worse.",
    "Acceptable but I expected a bit more.",
    "Gets the job done. Won't be rushing back.",
    "Has both strengths and weaknesses.",
    "Passable. I've seen much better and much worse.",
    "Ordinary experience. Nothing to write home about.",
    "It's fine. Not particularly memorable.",
    "Mixed feelings overall. Some highs and lows.",
    "Mediocre but serviceable.",
    "Adequate but uninspiring.",
]

CATEGORIES = ["Movie", "Product", "Restaurant", "App", "Hotel", "Book"]

# ── Add noise / variation ────────────────────────────────────

PREFIXES = [
    "", "", "",   # Empty prefix most of the time (natural)
    "Honestly, ", "To be fair, ", "Overall, ",
    "In my opinion, ", "I have to say, ", "Surprisingly, ",
]

SUFFIXES = [
    "", "", "",   # Empty suffix most of the time
    " Would recommend.", " Won't be back.",
    " Very satisfied.", " Very disappointed.",
    " 5 stars.", " 1 star.", " Worth it.",
]

def make_review(templates):
    """Build a review with random prefix/suffix for variety."""
    base   = random.choice(templates)
    prefix = random.choice(PREFIXES)
    suffix = random.choice(SUFFIXES)
    return f"{prefix}{base}{suffix}".strip()

# ── Build dataset ────────────────────────────────────────────

rows = []
for _ in range(1000):
    sentiment = random.choices(
        ["positive", "negative", "neutral"],
        weights  = [45, 35, 20],   # Slightly imbalanced — like real data
    )[0]

    if sentiment == "positive":
        review = make_review(POSITIVE)
    elif sentiment == "negative":
        review = make_review(NEGATIVE)
    else:
        review = make_review(NEUTRAL)

    rows.append({
        "review"    : review,
        "sentiment" : sentiment,
        "category"  : random.choice(CATEGORIES),
        "rating"    : {
            "positive": random.randint(4, 5),
            "negative": random.randint(1, 2),
            "neutral" : random.randint(3, 3),
        }[sentiment],
        "length"    : len(review.split()),
    })

df = pd.DataFrame(rows)

os.makedirs("data", exist_ok=True)
df.to_csv("data/reviews.csv", index=False)

print(f"✅ Dataset created: data/reviews.csv")
print(f"   Total reviews  : {len(df)}")
print(f"\n   Sentiment breakdown:")
print(df["sentiment"].value_counts().to_string())
print(f"\n   Sample reviews:")
for _, row in df.groupby("sentiment").first().iterrows():
    print(f"   [{row.name}] {row['review'][:60]}...")