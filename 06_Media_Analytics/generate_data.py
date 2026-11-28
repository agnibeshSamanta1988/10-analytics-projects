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


rng = np.random.default_rng(606)
CH = ["TV", "Paid Search", "Brand Search", "Meta", "YouTube", "Display", "Affiliate", "Email"]
K = len(CH)
# position tendencies: probability of channel as first / middle / last touch
P_FIRST = np.array([.17, .16, .04, .24, .17, .16, .04, .02])
P_MID = np.array([.06, .16, .08, .20, .13, .19, .08, .10])
P_LAST = np.array([.02, .24, .24, .10, .04, .07, .14, .15])
# true causal lift on the log-odds of converting for each channel's first exposure (NOT exported)
LIFT = np.array([.42, .36, .08, .38, .34, .05, .12, .30])
DEVICE = ["Mobile", "Desktop", "Tablet", "Connected TV"]
n_j = 220_000
days = (END - pd.Timestamp("2023-01-01")).days
Q = pd.Timestamp("2023-01-01")
length = np.minimum(1 + rng.geometric(.40, n_j) - 1, 10)
start = (rng.random(n_j) * (days - 30)).astype(int)
season = pd.DatetimeIndex(Q + pd.to_timedelta(start, "D")).month.isin([11, 12])
intent = rng.normal(0, 1, n_j) + .25 * season          # unobserved purchase intent confounds attribution
seq = np.full((n_j, 10), -1)
cdf = lambda p: np.cumsum(p / p.sum())
seq[:, 0] = np.searchsorted(cdf(P_FIRST), rng.random(n_j))
for pos in range(1, 10):
    active = length > pos
    last = length == pos + 1
    for mask, base in ((active & ~last, P_MID), (active & last, P_LAST)):
        n = mask.sum()
        if not n:
            continue
        w = np.tile(base, (n, 1))
        # high-intent users search for the brand and click affiliates/email more often
        boost = np.clip(intent[mask], 0, None)[:, None] * np.array([0, .2, .9, 0, 0, 0, .5, .35])
        w = w * (1 + boost)
        c = np.cumsum(w / w.sum(1, keepdims=True), 1)
        seq[mask, pos] = (rng.random(n)[:, None] > c).sum(1).clip(0, K - 1)
exposed = np.stack([(seq == k).any(1) for k in range(K)], 1)
logit = -3.55 + exposed @ LIFT + .75 * intent + .06 * (length - 1)
converted = rng.random(n_j) < 1 / (1 + np.exp(-logit))
n_users = 150_000
user = rng.integers(0, n_users, n_j)

rows_j, rows_pos = np.nonzero(seq >= 0)
chan = seq[rows_j, rows_pos]
gap = rng.exponential(2.4, len(rows_j))
gap[rows_pos == 0] = 0
offs = pd.Series(gap).groupby(rows_j).cumsum().to_numpy()
ts = Q + pd.to_timedelta(start[rows_j] + np.minimum(offs, 29) + rng.random(len(rows_j)) * .02, "D")
dev = np.where(chan == 0, "Connected TV", rng.choice(DEVICE[:3], len(chan), p=[.64, .31, .05]))
itype = np.where(np.isin(chan, [0]), "view", np.where(np.isin(chan, [4, 5]), rng.choice(["view", "click"], len(chan), p=[.8, .2]),
                 np.where(chan == 3, rng.choice(["view", "click"], len(chan), p=[.55, .45]), "click")))
jid = ids("J", n_j, 7)
tp = pd.DataFrame({"user_id": ids("U", n_users)[user[rows_j]], "journey_id": jid[rows_j], "touch_timestamp": pd.DatetimeIndex(ts).floor("s"),
                   "channel": np.array(CH)[chan], "device": dev, "interaction_type": itype})
tp = tp.sort_values("touch_timestamp").reset_index(drop=True)
tp.insert(0, "touchpoint_id", ids("TP", len(tp), 8))

last_ts = pd.Series(ts).groupby(rows_j).max().to_numpy()
value = rng.lognormal(4.25, .5, n_j)
conv = pd.DataFrame({"journey_id": jid, "user_id": ids("U", n_users)[user], "journey_start_date": (Q + pd.to_timedelta(start, "D")),
                     "converted": converted.astype(int),
                     "conversion_timestamp": np.where(converted, (pd.DatetimeIndex(last_ts) + pd.Timedelta(hours=3)).floor("s"), np.datetime64("NaT", "ns")),
                     "revenue": np.where(converted, value.round(2), 0.0),
                     "customer_type": rng.choice(["New", "Returning"], n_j, p=[.68, .32]),
                     "region": rng.choice(STATES.region.unique(), n_j)})

# spend / delivery: daily x region x channel x tactic
dates = pd.date_range(Q, END)
DMA = [f"DMA{i:02d}" for i in range(1, 41)]
# annual budget by channel, matched roughly to journey volume
ANNUAL = np.array([620e3, 560e3, 150e3, 520e3, 330e3, 260e3, 170e3, 40e3])
CPM = np.array([24, 45, 30, 10, 13, 4, 14, 2.5])
CTR = np.array([.0005, .033, .12, .011, .006, .0012, .021, .028])
tactics = ["Prospecting", "Retargeting"]
REG = ["Northeast", "West", "South", "Midwest"]
spend_rows, imp_rows, clk_rows = [], [], []
seas = 1 + .25 * dates.month.isin([11, 12]) - .1 * (dates.month == 1)
for k, c in enumerate(CH):
    for r, reg in enumerate(REG):
        for ti, tac in enumerate(tactics):
            for dv, dshare in (("Mobile", .62), ("Desktop", .38)):
                base = ANNUAL[k] / 365 / 4 * [.7, .3][ti] * dshare
                wk = np.exp(rng.normal(0, .3, len(dates) // 7 + 2))
                s = base * seas * wk[(np.arange(len(dates))) // 7] * rng.lognormal(0, .12, len(dates))
                imp = rng.poisson(s / CPM[k] * 1000)
                clk = rng.binomial(imp, np.clip(CTR[k] * (1.5 if tac == "Retargeting" else 1) * rng.lognormal(0, .15, len(dates)), 0, 1))
                key = {"date": dates, "region": reg, "channel": c, "tactic": tac, "device": dv}
                spend_rows.append(pd.DataFrame({**key, "spend_usd": s.round(2)}))
                imp_rows.append(pd.DataFrame({**key, "impressions": imp, "viewable_impressions": rng.binomial(imp, .68)}))
                clk_rows.append(pd.DataFrame({**key, "clicks": clk, "landing_page_visits": rng.binomial(clk, .82)}))
spend = pd.concat(spend_rows, ignore_index=True)
imps = pd.concat(imp_rows, ignore_index=True)
clks = pd.concat(clk_rows, ignore_index=True)
spend.insert(0, "spend_id", ids("MS", len(spend), 8))
imps.insert(0, "impression_record_id", ids("IM", len(imps), 8))
clks.insert(0, "click_record_id", ids("CK", len(clks), 8))

ANNUAL_META = 520e3
# randomised geo holdout experiment: Meta switched off in half of 40 DMAs for 8 weeks (separate measurement from journeys)
weeks = pd.date_range("2025-01-06", periods=26, freq="W-MON")        # 18 pre-weeks + 8 test weeks
size = rng.lognormal(0, .45, len(DMA))
size = size / size.sum()
order = np.argsort(size)
test = np.zeros(len(DMA), bool)
for i in range(0, 40, 2):                                             # matched pairs by size
    test[order[i + rng.integers(2)]] = True
# the geo test covers ALL conversions; tracked journeys are a 2% sample of them (SAMPLE_RATE)
SAMPLE_RATE = .02
p_all = 1 / (1 + np.exp(-logit))
p_no_meta = 1 / (1 + np.exp(-(logit - exposed[:, 3] * LIFT[3])))
meta_share = 1 - p_no_meta.sum() / p_all.sum()
TRUE_GEO_LIFT = meta_share / (1 - meta_share)
weekly_total = converted.sum() / SAMPLE_RATE / (days / 7)
weekly_meta_spend = ANNUAL_META / 52
geo = []
week_eff = rng.normal(0, .035, len(weeks))
for d in range(40):
    for w in range(26):
        on = not (test[d] and w >= 18)
        mu = weekly_total * size[d] / (1 + TRUE_GEO_LIFT) * np.exp(week_eff[w] + rng.normal(0, .035)) * (1 + TRUE_GEO_LIFT if on else 1)
        geo.append((weeks[w], DMA[d], "holdout" if test[d] else "control", "pre" if w < 18 else "test", rng.poisson(mu),
                    round(weekly_meta_spend * size[d] * rng.lognormal(0, .06), 2) if on else 0.0))
geo = pd.DataFrame(geo, columns=["week_start", "dma", "geo_group", "period", "total_conversions", "meta_spend_usd"])
geo.insert(0, "geo_week_id", ids("GW", len(geo), 5))

blank(rng, tp, "device", .02); blank(rng, spend, "spend_usd", .004)
tp = duplicate_rows(rng, tp, .004)

meta = {"touchpoint_id": ("Touchpoint key", "ID"), "user_id": ("Pseudonymous user", "ID"), "journey_id": ("Path-to-purchase key (30-day window); journeys are a 2% tracked sample", "ID"),
        "touch_timestamp": ("Exposure or click time", "datetime"), "channel": ("Media channel (TV via household ACR match)", "category"), "device": ("Device", "category"),
        "interaction_type": ("view or click", "category"), "journey_start_date": ("First day of journey", "date"), "converted": ("Journey ended in purchase", "0/1"),
        "conversion_timestamp": ("Purchase time", "datetime"), "revenue": ("Order revenue", "USD"), "customer_type": ("New or returning", "category"),
        "region": ("Region", "category"), "spend_id": ("Spend record key", "ID"), "date": ("Day", "date"), "tactic": ("Prospecting or retargeting", "category"),
        "spend_usd": ("Media cost", "USD"), "impression_record_id": ("Impression record key", "ID"), "impressions": ("Served impressions", "count"),
        "viewable_impressions": ("Viewable impressions", "count"), "click_record_id": ("Click record key", "ID"), "clicks": ("Clicks", "count"),
        "landing_page_visits": ("Visits that loaded", "count"), "geo_week_id": ("Geo test record key", "ID"), "week_start": ("Week commencing", "date"),
        "dma": ("Test market", "ID"), "geo_group": ("Randomised arm (matched pairs)", "category"), "period": ("pre or test", "category"),
        "total_conversions": ("All sales conversions in market, all sources", "count"), "meta_spend_usd": ("Meta spend in market", "USD")}
save(spend, "media_spend.csv"); save(imps, "impressions.csv"); save(clks, "clicks.csv"); save(conv, "conversions.csv")
save(tp, "media_touchpoints.csv"); save(geo, "geo_experiment.csv")
(OUT / "_ground_truth").mkdir(exist_ok=True)
pd.DataFrame({"quantity": ["meta_incremental_share_of_conversions"], "value": [meta_share]}).to_csv(OUT / "_ground_truth" / "geo_truth.csv", index=False)
write_dictionary({"media_spend.csv": spend, "impressions.csv": imps, "clicks.csv": clks, "conversions.csv": conv, "media_touchpoints.csv": tp,
                  "geo_experiment.csv": geo}, meta)
