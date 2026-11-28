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


rng = np.random.default_rng(909)
REG = ["Northeast", "South", "Midwest", "West"]


def covariates(n):
    seg = rng.choice(["New", "Returning", "Loyal"], n, p=[.38, .42, .20])
    engagement = rng.normal(0, 1, n) + np.where(seg == "Loyal", .9, np.where(seg == "New", -.5, 0))
    pre_sessions = rng.poisson(np.exp(1.2 + .45 * engagement))
    pre_orders = rng.poisson(np.exp(-1.1 + .8 * engagement)) * (seg != "New")
    pre_revenue = np.where(pre_orders > 0, pre_orders * rng.lognormal(3.6, .45, n), 0).round(2)
    tenure = np.where(seg == "New", rng.integers(0, 30, n), rng.integers(30, 1500, n))
    return pd.DataFrame({"user_segment": seg, "device": rng.choice(["Mobile", "Desktop", "Tablet"], n, p=[.64, .31, .05]), "region": rng.choice(REG, n),
                         "tenure_days": tenure, "pre_sessions_28d": pre_sessions, "pre_orders_28d": pre_orders, "pre_revenue_28d": pre_revenue}), engagement


assign, outcomes, events = [], [], []
# ---------- EXP001: randomised 10%-off checkout incentive, 14-day test ----------
n = 200_000
cov, eng = covariates(n)
variant = np.where(rng.random(n) < .5, "treatment", "control")
start = pd.Timestamp("2025-03-03") + pd.to_timedelta(rng.integers(0, 14, n), "D")
uid = ids("U1-", n, 6)
exposed = (variant == "treatment") & (rng.random(n) < .90)
base_logit = -2.55 + .75 * eng + .1 * (cov.device == "Desktop").to_numpy()
effect = np.select([cov.user_segment == "New", cov.user_segment == "Returning"], [.34, .12], -.01)
effect = effect + .08 * (cov.device == "Mobile").to_numpy()
conv = rng.random(n) < 1 / (1 + np.exp(-(base_logit + effect * exposed)))
gross = rng.lognormal(3.75 + .12 * np.clip(eng, -2, 2), .5, n)
revenue = np.where(conv, gross * np.where(exposed, .90, 1.0), 0).round(2)
margin = np.where(conv, revenue - gross * .55, 0).round(2)
assign.append(pd.DataFrame({"user_id": uid, "experiment_id": "EXP001", "variant": variant, "assignment_date": start}).join(cov))
outcomes.append(pd.DataFrame({"user_id": uid, "experiment_id": "EXP001", "variant": variant, "exposed": exposed.astype(int), "converted": conv.astype(int),
                              "revenue": revenue, "gross_margin": margin, "sessions": rng.poisson(np.exp(.7 + .35 * eng)), "observation_days": 14}))
ci = np.where(conv)[0]
events.append(pd.DataFrame({"experiment_id": "EXP001", "user_id": uid[ci], "market": cov.region.to_numpy()[ci],
                            "event_date": start[ci] + pd.to_timedelta(rng.integers(0, 14, len(ci)), "D"), "event_type": "purchase", "revenue": revenue[ci]}))
# ---------- EXP002: SELF-SELECTED loyalty-app opt-in (observational) ----------
n = 70_000
cov, eng = covariates(n)
p_opt = 1 / (1 + np.exp(-(-1.35 + 1.0 * eng + .0004 * cov.tenure_days.to_numpy() + .35 * (cov.device == "Mobile").to_numpy())))
opt = rng.random(n) < p_opt
uid = ids("U2-", n, 6)
start = pd.Series(pd.Timestamp("2025-05-01"), index=range(n))
TRUE_ATT_002 = 6.0
base_spend = np.exp(2.75 + .55 * eng) + .15 * cov.pre_revenue_28d.to_numpy()
spend60 = np.clip(base_spend * rng.gamma(3, 1 / 3, n) + TRUE_ATT_002 * opt + rng.normal(0, 6, n), 0, None).round(2)
assign.append(pd.DataFrame({"user_id": uid, "experiment_id": "EXP002", "variant": np.where(opt, "treatment", "control"), "assignment_date": start}).join(cov))
outcomes.append(pd.DataFrame({"user_id": uid, "experiment_id": "EXP002", "variant": np.where(opt, "treatment", "control"), "exposed": opt.astype(int),
                              "converted": (spend60 > 12).astype(int), "revenue": spend60, "gross_margin": (spend60 * .45).round(2),
                              "sessions": rng.poisson(np.exp(1.3 + .4 * eng)), "observation_days": 60}))
# ---------- EXP003: free-shipping rollout in 10 of 40 markets (difference-in-differences) ----------
weeks = pd.date_range("2025-01-06", periods=40, freq="W-MON")          # 28 pre, 12 post
mk = ids("MKT", 40, 2)
size = rng.lognormal(0, .35, 40)
treated_mkts = rng.choice(40, 10, replace=False)
common = np.cumsum(rng.normal(.002, .018, 40))
TRUE_LIFT_003 = .075
rows = []
for m in range(40):
    for w in range(40):
        post = (w >= 28) and (m in treated_mkts)
        lam = 95 * size[m] * np.exp(common[w] + rng.normal(0, .03)) * (1 + TRUE_LIFT_003 if post else 1)
        k = rng.poisson(lam)
        rows.append(pd.DataFrame({"experiment_id": "EXP003", "user_id": ids("U3-", 1, 6)[0], "market": mk[m], "event_date": weeks[w] + pd.to_timedelta(rng.integers(0, 7, k), "D"),
                                  "event_type": "purchase", "revenue": rng.lognormal(3.8, .5, k).round(2)}))
e3 = pd.concat(rows, ignore_index=True)
e3["user_id"] = ids("U3-", len(e3), 7)
events.append(e3)
n3 = 40
assign.append(pd.DataFrame({"user_id": mk, "experiment_id": "EXP003", "variant": np.where(np.isin(np.arange(40), treated_mkts), "treatment", "control"),
                            "assignment_date": weeks[28], "user_segment": "Market", "device": "All", "region": rng.choice(REG, 40), "tenure_days": 0,
                            "pre_sessions_28d": 0, "pre_orders_28d": 0, "pre_revenue_28d": 0.0}))

assignments = pd.concat(assign, ignore_index=True)
outs = pd.concat(outcomes, ignore_index=True)
ev = pd.concat(events, ignore_index=True)
ev.insert(0, "event_id", ids("EV", len(ev), 7))
control = outs[outs.variant == "control"].reset_index(drop=True)
treatment = outs[outs.variant == "treatment"].reset_index(drop=True)
# data-quality challenges: contaminated users appear in both arms; duplicated event rows
cont = assignments[(assignments.experiment_id == "EXP001") & (assignments.variant == "control")].sample(450, random_state=1).copy()
cont["variant"] = "treatment"
assignments = pd.concat([assignments, cont], ignore_index=True)
ev = duplicate_rows(rng, ev, .003)
blank(rng, assignments, "device", .01)

meta = {"user_id": ("User key (market key for EXP003 assignments)", "ID"), "experiment_id": ("EXP001 randomised offer; EXP002 self-selected app; EXP003 market rollout", "category"),
        "variant": ("treatment or control", "category"), "assignment_date": ("Enrolment date", "date"), "user_segment": ("Lifecycle segment at assignment", "category"),
        "device": ("Device", "category"), "region": ("Region", "category"), "tenure_days": ("Account age at assignment", "days"), "pre_sessions_28d": ("Sessions in 28 days BEFORE assignment", "count"),
        "pre_orders_28d": ("Orders in 28 days before", "count"), "pre_revenue_28d": ("Revenue in 28 days before", "USD"), "exposed": ("Actually saw/received the treatment", "0/1"),
        "converted": ("Purchased in window (EXP002: spend > $12)", "0/1"), "revenue": ("Revenue in observation window (net of discount)", "USD"), "gross_margin": ("Revenue minus product cost", "USD"),
        "sessions": ("Sessions in window", "count"), "observation_days": ("Window length", "days"), "event_id": ("Event key", "ID"), "market": ("Region or market", "category"),
        "event_date": ("Event date", "date"), "event_type": ("Event", "category")}
save(assignments, "experiment_assignments.csv"); save(control, "control_group.csv"); save(treatment, "treatment_group.csv"); save(ev, "conversion_events.csv")
write_dictionary({"experiment_assignments.csv": assignments, "control_group.csv": control, "treatment_group.csv": treatment, "conversion_events.csv": ev}, meta)
(OUT / "_ground_truth").mkdir(exist_ok=True)
pd.DataFrame({"quantity": ["EXP002_true_effect_usd", "EXP003_true_relative_lift"], "value": [TRUE_ATT_002, TRUE_LIFT_003]}).to_csv(OUT / "_ground_truth" / "causal_truth.csv", index=False)
