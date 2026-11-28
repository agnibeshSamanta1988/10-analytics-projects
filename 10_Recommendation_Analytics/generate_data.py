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


rng = np.random.default_rng(1010)
S, E = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31")
D = (E - S).days + 1
NU, NI, K = 30_000, 3_000, 10
CATS = {"Electronics": ["Headphones", "Smart Home", "Chargers"], "Home": ["Kitchen", "Decor", "Bedding"], "Beauty": ["Skincare", "Haircare", "Fragrance"],
        "Sports": ["Fitness", "Outdoor", "Cycling"], "Books": ["Fiction", "Business", "Children"], "Toys": ["Puzzles", "STEM", "Games"],
        "Grocery": ["Coffee", "Snacks", "Organic"], "Fashion": ["Shoes", "Bags", "Basics"]}
subs = [(c, s) for c, v in CATS.items() for s in v]
isub = rng.integers(0, len(subs), NI)
sub_vec = rng.normal(0, 1, (len(subs), K))
tier = rng.choice([0, 1, 2], NI, p=[.35, .45, .2])
item_vec = .65 * sub_vec[isub] + .75 * rng.normal(0, 1, (NI, K))
quality = rng.normal(0, 1, NI)
pop = rng.pareto(1.35, NI) + .15
launch = np.where(rng.random(NI) < .82, 0, rng.integers(30, D - 20, NI))
base_price = np.array([{"Electronics": 55, "Home": 35, "Beauty": 24, "Sports": 38, "Books": 15, "Toys": 22, "Grocery": 12, "Fashion": 42}[subs[s][0]] for s in isub])
price = (base_price * np.array([.7, 1.0, 1.6])[tier] * rng.lognormal(0, .2, NI)).round(2)
iid = ids("I", NI, 5)
brand = np.array([f"Brand{i:02d}" for i in rng.integers(1, 41, NI)])
TAGS = {0: "value budget everyday", 1: "classic reliable popular", 2: "premium luxury design"}
catalog = pd.DataFrame({"product_id": iid, "category": [subs[s][0] for s in isub], "subcategory": [subs[s][1] for s in isub], "brand": brand,
                        "price_tier": np.array(["Budget", "Mid", "Premium"])[tier], "price": price, "launch_date": S + pd.to_timedelta(launch, "D")})
word_bank = np.array(["compact", "durable", "eco", "gift", "wireless", "organic", "portable", "handmade", "classic", "pro", "family", "travel"])
sub_words = {s: rng.choice(word_bank, 4, replace=False) for s in range(len(subs))}
catalog["description"] = [f"{subs[s][1]} {TAGS[t]} {' '.join(rng.choice(sub_words[s], 2, replace=False))}" for s, t in zip(isub, tier)]

# users: preference vector built from a few favourite subcategories
fav = np.stack([rng.choice(len(subs), 3, replace=False) for _ in range(NU)])
w = rng.dirichlet([3, 1.5, .8], NU)
user_vec = np.einsum("uf,ufk->uk", w, sub_vec[fav]) + .45 * rng.normal(0, 1, (NU, K))
affinity_price = rng.choice([0, 1, 2], NU, p=[.35, .45, .2])
activity = rng.lognormal(0, .9, NU)
joined = np.where(rng.random(NU) < .7, 0, rng.integers(0, D - 10, NU))

N_EV = 620_000
u = rng.choice(NU, N_EV, p=activity / activity.sum())
day = joined[u] + (rng.random(N_EV) * (D - joined[u])).astype(int)
# draw items: softmax over taste + popularity + price fit, restricted to launched items
item = np.empty(N_EV, int)
order = np.argsort(day)
for chunk in np.array_split(order, 310):
    avail = np.where(launch <= day[chunk].min())[0]
    uc = u[chunk]
    score = (user_vec[uc] @ item_vec[avail].T) * .62 + np.log(pop[avail]) * .85 + .25 * quality[avail]
    score -= .5 * np.abs(affinity_price[uc][:, None] - tier[avail][None, :])
    fresh = (day[chunk].min() - launch[avail] < 90) & (launch[avail] > 0)
    score += .8 * fresh
    g = rng.gumbel(0, 1, score.shape)
    item[chunk] = avail[np.argmax(score + g, 1)]
fit = np.einsum("ij,ij->i", user_vec[u], item_vec[item]) * .25 + .45 * quality[item]
p_cart = 1 / (1 + np.exp(-(-2.1 + .55 * fit)))
p_buy_given_cart = 1 / (1 + np.exp(-(-.1 + .35 * fit)))
cart = rng.random(N_EV) < p_cart
wish = (~cart) & (rng.random(N_EV) < p_cart * .5)
buy = cart & (rng.random(N_EV) < p_buy_given_cart * 1.35)
ts = S + pd.to_timedelta(day, "D") + pd.to_timedelta(rng.integers(0, 86400, N_EV), "s")
etype = np.where(cart, "add_to_cart", np.where(wish, "wishlist", "view"))
inter = pd.DataFrame({"customer_id": ids("C", NU, 6)[u], "product_id": iid[item], "event_timestamp": ts, "event_type": etype,
                      "device": rng.choice(["Mobile", "Desktop", "App"], N_EV, p=[.4, .25, .35]), "dwell_seconds": (rng.lognormal(3, .8, N_EV) * np.exp(.12 * np.clip(fit, -3, 3))).round(1)})
inter = inter.sort_values("event_timestamp").reset_index(drop=True)
inter.insert(0, "interaction_id", ids("IN", len(inter), 7))

bi = np.where(buy)[0]
qty = 1 + rng.poisson(.15, len(bi))
purch = pd.DataFrame({"customer_id": ids("C", NU, 6)[u[bi]], "product_id": iid[item[bi]], "purchase_timestamp": ts[bi] + pd.to_timedelta(rng.integers(60, 3600, len(bi)), "s"),
                      "quantity": qty, "unit_price": price[item[bi]]})
purch["revenue"] = (purch.quantity * purch.unit_price).round(2)
purch = purch.sort_values("purchase_timestamp").reset_index(drop=True)
purch.insert(0, "purchase_id", ids("PU", len(purch), 7))

ri = bi[rng.random(len(bi)) < min(1, 100_000 / len(bi))]
rating = np.clip(np.round(3.6 + .45 * fit[ri] + .25 * quality[item[ri]] + rng.normal(0, .8, len(ri))), 1, 5).astype(int)
ratings = pd.DataFrame({"customer_id": ids("C", NU, 6)[u[ri]], "product_id": iid[item[ri]], "rating": rating,
                        "rating_date": (ts[ri] + pd.to_timedelta(rng.integers(1, 21, len(ri)), "D")).normalize()})
ratings = ratings[ratings.rating_date <= E].sort_values("rating_date").reset_index(drop=True)
ratings.insert(0, "rating_id", ids("RA", len(ratings), 7))

blank(rng, inter, "dwell_seconds", .05); blank(rng, catalog, "brand", .02)
inter = duplicate_rows(rng, inter, .002)

meta = {"product_id": ("Product key", "ID"), "category": ("Category", "category"), "subcategory": ("Subcategory", "category"), "brand": ("Brand (fictional)", "category"),
        "price_tier": ("Price tier", "category"), "price": ("List price", "USD"), "launch_date": ("Date first available", "date"), "description": ("Attribute keywords", "text"),
        "interaction_id": ("Interaction key", "ID"), "customer_id": ("Customer key", "ID"), "event_timestamp": ("Time", "datetime"), "event_type": ("view, wishlist, add_to_cart", "category"),
        "device": ("Device", "category"), "dwell_seconds": ("Time on product page", "seconds"), "purchase_id": ("Purchase line key", "ID"), "purchase_timestamp": ("Time", "datetime"),
        "quantity": ("Units", "units"), "unit_price": ("Price", "USD"), "revenue": ("quantity x price", "USD"), "rating_id": ("Rating key", "ID"), "rating": ("Stars", "1-5"), "rating_date": ("Date", "date")}
save(inter, "customer_interactions.csv"); save(catalog, "product_catalog.csv"); save(purch, "purchase_history.csv"); save(ratings, "product_ratings.csv")
write_dictionary({"customer_interactions.csv": inter, "product_catalog.csv": catalog, "purchase_history.csv": purch, "product_ratings.csv": ratings}, meta)
