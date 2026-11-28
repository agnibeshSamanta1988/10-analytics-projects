"""Synthetic data generator. All data produced here is SYNTHETIC (simulated), seeded and reproducible.
Run from any directory:  python generate_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")
STATES = pd.DataFrame(
    [("CA", "Los Angeles", "West", .17), ("TX", "Houston", "South", .13), ("FL", "Miami", "South", .09),
     ("NY", "New York", "Northeast", .10), ("PA", "Philadelphia", "Northeast", .06), ("IL", "Chicago", "Midwest", .07),
     ("OH", "Columbus", "Midwest", .05), ("GA", "Atlanta", "South", .05), ("NC", "Charlotte", "South", .05),
     ("MI", "Detroit", "Midwest", .05), ("WA", "Seattle", "West", .05), ("AZ", "Phoenix", "West", .04),
     ("MA", "Boston", "Northeast", .04), ("CO", "Denver", "West", .03), ("VA", "Richmond", "South", .02)],
    columns=["state", "city", "region", "weight"])


def ids(prefix, n, width=7, start=1):
    return np.array([f"{prefix}{i:0{width}d}" for i in range(start, start + n)], dtype=object)


def blank(rng, df, col, frac):
    """Inject missing values completely at random."""
    df.loc[rng.random(len(df)) < frac, col] = np.nan
    return df


def duplicate_rows(rng, df, frac):
    """Append exact duplicate records (simulates double-loading in a pipeline) and shuffle."""
    dup = df.sample(frac=frac, random_state=int(rng.integers(1e9)))
    return pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def save(df, name):
    df.to_csv(OUT / name, index=False, date_format="%Y-%m-%d %H:%M:%S" if name.endswith("_ts.csv") else None)
    print(f"{name:32s} {len(df):>9,} rows  {df.shape[1]:>3} cols")


def write_dictionary(tables, meta):
    """tables: {file: DataFrame}; meta: {column or file.column: (definition, unit)}. Fails if a column is undocumented."""
    rows = []
    for fname, df in tables.items():
        for col in df.columns:
            key = f"{fname}.{col}" if f"{fname}.{col}" in meta else col
            if key not in meta:
                raise KeyError(f"No data dictionary entry for {fname}.{col}")
            definition, unit = meta[key]
            rows.append(dict(file=fname, column=col, datatype=str(df[col].dtype), definition=definition, unit=unit,
                             missing_pct=round(float(df[col].isna().mean()) * 100, 2), provenance="synthetic"))
    pd.DataFrame(rows).to_csv(OUT / "data_dictionary.csv", index=False)
    print(f"data_dictionary.csv              {len(rows):>9,} columns documented")


rng = np.random.default_rng(808)
S, E = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31")
D = (E - S).days + 1
BRANDS = ["Verdant", "Northpeak", "Lumora", "Kestrel"]           # Verdant is the client brand (all fictional)
SHARE = np.array([.34, .28, .22, .16])
ASPECTS = ["battery", "sound", "comfort", "price", "durability", "app", "service", "delivery"]
A_W = np.array([.17, .19, .12, .15, .10, .11, .10, .06])
# base probability a mention of (brand, aspect) is positive
BASE = np.array([[.62, .74, .70, .48, .64, .66, .55, .68],
                 [.66, .68, .58, .44, .72, .55, .60, .70],
                 [.52, .60, .66, .74, .46, .58, .50, .62],
                 [.70, .78, .50, .32, .66, .50, .46, .60]])
PHRASE = {
    "battery": (["battery lasts all week", "the battery life is excellent", "charging is quick and the battery holds up", "I rarely need to charge it", "battery easily gets me through long trips"],
                ["the battery drains fast", "battery life is disappointing", "it dies by lunchtime", "charging takes forever", "the battery keeps dropping overnight"]),
    "sound": (["the sound quality is superb", "audio is rich and clear", "bass is punchy and balanced", "calls sound crisp", "it sounds better than I expected"],
              ["the sound is muddy", "audio keeps crackling", "the bass is weak", "people cannot hear me on calls", "sound quality is flat"]),
    "comfort": (["it is very comfortable", "the fit is great for long sessions", "light and easy to wear", "ear tips fit perfectly"],
                ["it hurts after an hour", "the fit is loose", "it feels bulky", "it keeps falling out"]),
    "price": (["great value for the money", "fairly priced for what you get", "an absolute bargain", "worth every dollar"],
              ["way too expensive", "overpriced for what it does", "not worth the price", "the price is hard to justify"]),
    "durability": (["build quality feels solid", "it survived several drops", "very sturdy so far", "still works like new after months"],
                   ["it broke within weeks", "the hinge cracked", "feels flimsy", "stopped working after a month"]),
    "app": (["the app is smooth and intuitive", "pairing was instant", "the companion app is really useful", "firmware updates installed without fuss"],
            ["the app keeps crashing", "pairing fails constantly", "the latest update broke features", "the app is confusing"]),
    "service": (["support resolved my issue quickly", "customer service was friendly and helpful", "the warranty replacement was painless"],
                ["customer service never replied", "support was useless", "the warranty claim was a nightmare"]),
    "delivery": (["it arrived early and well packed", "delivery was fast", "packaging was excellent"],
                 ["delivery was late", "the box arrived damaged", "shipping took weeks"])}
OPEN = ["", "", "Honestly, ", "So far ", "After two weeks, ", "Update: ", "Just my take: ", "For my commute, ", "Bought it last month and "]
HEDGE = ["", "", "", " I guess", " in my experience", " so far", ", to be fair"]
NEUTRAL = ["just unboxed it", "does what the box says", "using it at work", "it is an average product", "will report back later", "picked one up yesterday"]
SARCASM = ["great, it died again, love that for me", "fantastic, another update that breaks everything", "wonderful, support put me on hold for an hour"]
PRODUCTS = {"Verdant": ["Verdant Pulse 3", "Verdant Halo"], "Northpeak": ["Northpeak Summit", "Northpeak Trail"], "Lumora": ["Lumora Glow", "Lumora Lite"], "Kestrel": ["Kestrel Air", "Kestrel Pro"]}


def p_pos(b, a, day):
    """Event calendar: Verdant firmware fault (Jun-Oct 2024), Verdant sound upgrade (from Mar 2025), Northpeak price rise (2025)."""
    p = BASE[b, a].copy() if np.ndim(a) else BASE[b, a]
    p = np.full(len(day), 0.0) + p
    date_off = lambda d: (pd.Timestamp(d) - S).days
    fw = (day >= date_off("2024-06-01")) & (day < date_off("2024-11-01"))
    p = np.where((b == 0) & fw & np.isin(a, [0, 5]), p - .38, p)
    p = np.where((b == 0) & fw & (a == 6), p - .20, p)
    p = np.where((b == 0) & (day >= date_off("2025-03-01")) & (a == 1), p + .14, p)
    p = np.where((b == 1) & (day >= date_off("2025-01-01")) & (a == 3), p - .18, p)
    p = p + .04 * (b == 0) * (day / D)
    return np.clip(p, .04, .96)


def compose(n, brand, day, max_aspects=3, neutral_rate=.12):
    k = rng.choice(np.arange(1, max_aspects + 1), n, p=np.array([.6, .3, .1][:max_aspects]) / sum([.6, .3, .1][:max_aspects]))
    asp = rng.choice(8, (n, max_aspects), p=A_W)
    pos = np.stack([rng.random(n) < p_pos(brand, asp[:, j], day) for j in range(max_aspects)], 1)
    texts, score = [], np.empty(n)
    r = rng.random((n, 4))
    for i in range(n):
        if r[i, 0] < neutral_rate:
            texts.append(f"{OPEN[int(r[i,1]*len(OPEN))]}{NEUTRAL[int(r[i,2]*len(NEUTRAL))]} - {BRANDS[brand[i]]}")
            score[i] = 0
            continue
        if r[i, 0] > .975:
            texts.append(f"{SARCASM[int(r[i,2]*3)]} ({BRANDS[brand[i]]})")
            score[i] = -1
            continue
        parts, vals = [], []
        for j in range(k[i]):
            a = ASPECTS[asp[i, j]]
            bank = PHRASE[a][0 if pos[i, j] else 1]
            ph = bank[int(rng.integers(len(bank)))]
            if parts:
                ph = (" but " if vals[-1] != (1 if pos[i, j] else -1) else " and ") + ph
            parts.append(ph)
            vals.append(1 if pos[i, j] else -1)
        text = f"{OPEN[int(r[i,1]*len(OPEN))]}{''.join(parts)}{HEDGE[int(r[i,3]*len(HEDGE))]}."
        if r[i, 2] < .55:
            text = f"{PRODUCTS[BRANDS[brand[i]]][int(r[i,3]*2)]}: {text}" if r[i, 2] < .3 else f"{text} #{BRANDS[brand[i]]}"
        if r[i, 1] > .97 and len(text) > 20:
            c = int(r[i, 3] * (len(text) - 2))
            text = text[:c] + text[c + 1:]
        texts.append(text[0].upper() + text[1:])
        score[i] = np.mean(vals)
    return np.array(texts, dtype=object), score


def days_for(n, brand):
    base = 1 + .3 * np.isin(pd.date_range(S, E).month, [11, 12]) + .00035 * np.arange(D)
    p = base / base.sum()
    d = rng.choice(D, n, p=p)
    # incident-driven volume spike for the client brand
    spike = (brand == 0) & (rng.random(n) < .10)
    a, b = (pd.Timestamp("2024-06-01") - S).days, (pd.Timestamp("2024-09-01") - S).days
    d[spike] = rng.integers(a, b, spike.sum())
    return d


# social posts
n = 150_000
b = rng.choice(4, n, p=SHARE); d = days_for(n, b)
txt, sc = compose(n, b, d, 2, .2)
platform = rng.choice(["X", "Instagram", "TikTok", "Reddit", "Facebook"], n, p=[.28, .24, .2, .16, .12])
followers = rng.lognormal(5.8, 1.6, n).astype(int)
rate = rng.beta(1.6, 38, n) * (1 + .5 * (sc < 0)) * pd.Series(platform).map({"TikTok": 1.8, "Instagram": 1.35, "X": .8, "Reddit": 1.0, "Facebook": .7}).to_numpy()
impressions = (followers * rng.lognormal(0, .5, n) + 30).astype(int)
posts = pd.DataFrame({"post_id": ids("SP", n, 7), "posted_at": S + pd.to_timedelta(d, "D") + pd.to_timedelta(rng.integers(0, 86400, n), "s"),
                      "platform": platform, "brand": np.array(BRANDS)[b], "post_text": txt, "author_followers": followers, "impressions": impressions,
                      "likes": rng.binomial(impressions, np.clip(rate, 0, .6)), "shares": rng.binomial(impressions, np.clip(rate * .12, 0, .2)),
                      "comments": rng.binomial(impressions, np.clip(rate * .09, 0, .2)), "country": rng.choice(["US", "UK", "CA", "AU", "DE"], n, p=[.58, .17, .11, .08, .06])})
# reviews
n = 120_000
b = rng.choice(4, n, p=SHARE); d = days_for(n, b)
txt, sc = compose(n, b, d, 3, .04)
rating = np.clip(np.round(3.15 + 1.65 * sc + rng.normal(0, .65, n)), 1, 5).astype(int)
reviews = pd.DataFrame({"review_id": ids("RV", n, 7), "review_date": S + pd.to_timedelta(d, "D"), "brand": np.array(BRANDS)[b],
                        "product_name": [PRODUCTS[BRANDS[i]][j] for i, j in zip(b, rng.integers(0, 2, n))], "retailer": rng.choice(["Amazon", "Brand Site", "ElectroHub", "MegaMart"], n, p=[.46, .2, .2, .14]),
                        "rating": rating, "review_text": txt, "verified_purchase": (rng.random(n) < .78).astype(int), "helpful_votes": rng.poisson(.6 + 1.2 * (rating <= 2)),
                        "region": rng.choice(["Northeast", "South", "Midwest", "West"], n)})
# media / web mentions (may reference a competitor too)
n = 200_000
b = rng.choice(4, n, p=SHARE); d = days_for(n, b)
second = (b + rng.integers(1, 4, n)) % 4
two = rng.random(n) < .14
short, sc = compose(n, b, d, 1, .45)
CITIES = ["Boston", "London", "Toronto", "Austin", "Berlin", "Sydney", "Chicago", "Seattle"]
PEOPLE = ["Maya Ortiz", "Daniel Reyes", "Priya Nair", "Tom Becker", "Lena Fischer"]
ci, pi, r = rng.integers(0, len(CITIES), n), rng.integers(0, len(PEOPLE), n), rng.random(n)
ment = []
for i in range(n):
    t = short[i]
    if two[i]:
        t += f" Compared with {BRANDS[second[i]]}."
    if r[i] < .08:
        t += f" Reviewer {PEOPLE[pi[i]]} reported from {CITIES[ci[i]]}."
    elif r[i] < .2:
        t += f" Seen at ElectroHub in {CITIES[ci[i]]}."
    ment.append(t)
mentions = pd.DataFrame({"mention_id": ids("BM", n, 7), "mention_date": S + pd.to_timedelta(d, "D"), "source_type": rng.choice(["News", "Blog", "Forum", "Video", "Podcast"], n, p=[.2, .24, .34, .16, .06]),
                         "brand": np.array(BRANDS)[b], "mention_text": ment, "reach": rng.lognormal(7.0, 1.4, n).astype(int)})
# survey tracker: respondent x brand
NR, waves = 25_000, pd.date_range("2023-01-01", periods=12, freq="QS")
wave = rng.integers(0, 12, NR)
rid = ids("RS", NR, 6)
age = rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], NR, p=[.14, .24, .22, .2, .2])
gender = rng.choice(["Female", "Male", "Other"], NR, p=[.5, .48, .02])
weight = rng.lognormal(0, .25, NR)
AW = np.array([.64, .58, .41, .36])
ATTR = {"quality": [.72, .70, .52, .80], "value": [.55, .50, .78, .34], "innovation": [.64, .56, .50, .78], "trust": [.68, .74, .54, .62], "style": [.60, .46, .66, .74]}
util = np.empty((NR, 4)); recs = []
for bi, br in enumerate(BRANDS):
    q = waves[wave]
    fw = ((q >= "2024-07-01") & (q <= "2024-10-01")).astype(float) * (bi == 0)
    aware = rng.random(NR) < np.clip(AW[bi] + .006 * wave * (1.4 if bi == 0 else .6), 0, .95)
    latent = rng.normal(0, 1, NR)
    scores = {a: np.clip(np.round(1 + 6 * (v[bi] - (.14 * fw if a in ("trust", "quality") else 0)) + .8 * latent + rng.normal(0, 1, NR)), 1, 7) for a, v in ATTR.items()}
    util[:, bi] = np.where(aware, .55 * scores["quality"] + .35 * scores["value"] + .25 * scores["innovation"] + .45 * scores["trust"] + .15 * scores["style"] + rng.gumbel(0, 1, NR), -1e9)
    df = pd.DataFrame({"respondent_id": rid, "survey_wave": waves[wave], "age_band": age, "gender": gender, "weight": weight.round(3), "brand": br, "aware": aware.astype(int)})
    for a in ATTR:
        df[f"{a}_score"] = np.where(aware, scores[a], np.nan)
    df["consideration"] = (aware & (rng.random(NR) < 1 / (1 + np.exp(-(scores["quality"] + scores["trust"] - 8.5) / 1.3)))).astype(int)
    recs.append(df)
survey = pd.concat(recs, ignore_index=True)
pref = np.where(util.max(1) > -1e8, util.argmax(1), -1)
survey["preferred"] = (survey.brand.map({b_: i for i, b_ in enumerate(BRANDS)}).to_numpy() == np.tile(pref, 4)).astype(int)
survey.insert(0, "response_id", ids("SR", len(survey), 7))
survey = survey.sort_values(["respondent_id", "brand"]).reset_index(drop=True)

blank(rng, reviews, "region", .06); blank(rng, posts, "country", .03); blank(rng, mentions, "reach", .02)
posts = duplicate_rows(rng, posts, .006); reviews = duplicate_rows(rng, reviews, .003)

meta = {"post_id": ("Post key", "ID"), "posted_at": ("Timestamp", "datetime"), "platform": ("Social platform", "category"), "brand": ("Brand referenced (fictional)", "category"),
        "post_text": ("Post text (templated synthetic language)", "text"), "author_followers": ("Followers", "count"), "impressions": ("Impressions", "count"), "likes": ("Likes", "count"),
        "shares": ("Shares", "count"), "comments": ("Comments", "count"), "country": ("Country", "code"), "review_id": ("Review key", "ID"), "review_date": ("Date", "date"),
        "product_name": ("Product", "category"), "retailer": ("Retailer", "category"), "rating": ("Star rating", "1-5"), "review_text": ("Review text (templated synthetic language)", "text"),
        "verified_purchase": ("Verified", "0/1"), "helpful_votes": ("Helpful votes", "count"), "region": ("Region", "category"), "mention_id": ("Mention key", "ID"),
        "mention_date": ("Date", "date"), "source_type": ("Source", "category"), "mention_text": ("Mention text", "text"), "reach": ("Estimated audience", "people"),
        "response_id": ("Survey record key", "ID"), "respondent_id": ("Respondent", "ID"), "survey_wave": ("Quarterly wave", "date"), "age_band": ("Age", "category"),
        "gender": ("Gender", "category"), "weight": ("Post-stratification weight", "ratio"), "aware": ("Aided awareness", "0/1"), "quality_score": ("Quality rating (aware only)", "1-7"),
        "value_score": ("Value rating", "1-7"), "innovation_score": ("Innovation rating", "1-7"), "trust_score": ("Trust rating", "1-7"), "style_score": ("Style rating", "1-7"),
        "consideration": ("Would consider", "0/1"), "preferred": ("First-choice brand", "0/1")}
save(posts, "social_media_posts.csv"); save(reviews, "customer_reviews.csv"); save(mentions, "brand_mentions.csv"); save(survey, "survey_responses.csv")
write_dictionary({"social_media_posts.csv": posts, "customer_reviews.csv": reviews, "brand_mentions.csv": mentions, "survey_responses.csv": survey}, meta)
