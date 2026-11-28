# Business Analytics Projects

**Ten end-to-end analytics case studies covering customers, marketing, forecasting, lifetime value, churn, media, pricing, brand, experimentation and recommendations.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![Projects](https://img.shields.io/badge/Projects-10-1F4E79)
![Data](https://img.shields.io/badge/Data-Synthetic%20%2B%201%20real%20dataset-6C7A89)

Each project is an independent Jupyter notebook with its own datasets, data dictionary and data generator. Every one follows the same path: business problem, data quality, statistics, modelling, validation, KPIs, recommendations and financial impact.

> [!IMPORTANT]
> **The data is synthetic** (except one public dataset used for validation in Project 04). All companies and brands are fictional. The results demonstrate analytical method and are **not** market facts. Simulated data also tends to flatter models, so expect weaker performance on real data.

## Contents

- [At a glance](#at-a-glance)
- [How each notebook is organised](#how-each-notebook-is-organised)
- Projects: [01 Customer](#01--customer-analytics) · [02 Marketing](#02--marketing-analytics) · [03 Forecasting](#03--predictive-analytics) · [04 Lifetime value](#04--customer-lifetime-value) · [05 Churn](#05--churn-analytics) · [06 Media](#06--media-analytics) · [07 Pricing](#07--pricing-analytics) · [08 Brand](#08--brand-analytics) · [09 Experimentation](#09--experimentation-and-causal-analytics) · [10 Recommendations](#10--recommendation-analytics)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Data, provenance and quality](#data-provenance-and-quality)
- [Tools and methods](#tools-and-methods)
- [Limitations](#limitations)

## At a glance

| # | Project | Business question | Headline result |
|---|---|---|---|
| 01 | [Customer](01_Customer_Analytics/Customer_Analytics.ipynb) | Who creates the value, and how do we get repeat purchases? | Top 20% of customers deliver 66% of revenue |
| 02 | [Marketing](02_Marketing_Analytics/Marketing_Analytics.ipynb) | What does each channel really add? | Incremental ROAS about 3.0x; budget re-mix modelled at +$3.6M revenue a year |
| 03 | [Forecasting](03_Predictive_Analytics/Predictive_Analytics.ipynb) | How much will we sell, and what stock do we need? | 34% lower error than a same-weekday baseline |
| 04 | [Lifetime value](04_Customer_Lifetime_Value/CLV_Analytics.ipynb) | What is a customer worth against what we pay? | CLV / CAC 4.3x; Paid Social falls below 3x |
| 05 | [Churn](05_Churn_Analytics/Churn_Analytics.ipynb) | Who will cancel, and does a retention offer work? | Offer cut 90-day churn by 1.85 points (randomised) |
| 06 | [Media](06_Media_Analytics/Media_Analytics.ipynb) | How much do attribution rules agree with an experiment? | Meta credited 13–25% by rules; experiment measured 12.5% |
| 07 | [Pricing](07_Pricing_Analytics/Pricing_Analytics.ipynb) | Where can price move, and do promotions pay? | 93% of promotion events lose money |
| 08 | [Brand](08_Brand_Analytics/Brand_Analytics.ipynb) | What drives brand perception? | Firmware fault cut net sentiment from +20 to +3 |
| 09 | [Experimentation](09_Experimentation/Experimentation_Analytics.ipynb) | Did the intervention *cause* value? | Discount lifts conversion but loses margin |
| 10 | [Recommendations](10_Recommendation_Analytics/Recommendation_Analytics.ipynb) | Does personalisation beat best-sellers? | Ranking quality (NDCG@10) up 166% |

## How each notebook is organised

```mermaid
flowchart LR
    A[Business problem<br/>and hypotheses] --> B[Data loading<br/>and quality checks]
    B --> C[Exploration and<br/>statistical tests]
    C --> D[Feature engineering<br/>and modelling]
    D --> E[Validation and<br/>diagnostics]
    E --> F[KPIs and<br/>dashboards]
    F --> G[Recommendations and<br/>financial impact]
```

All notebooks use the same 22 numbered sections. They include:

- a computed **executive summary** (Section 1) and a **hypothesis scorecard** that records what was *not* supported;
- findings written as **Observation → Evidence → Interpretation → Recommendation → Expected impact**;
- money figures described as **observed**, **model prediction** or **hypothetical scenario**;
- **ground-truth audits** in several appendices (02, 06, 07, 09), comparing estimates with the true simulated effects.

Each notebook contains 16 to 26 charts.

---

## 01 · Customer Analytics

📓 [`Customer_Analytics.ipynb`](01_Customer_Analytics/Customer_Analytics.ipynb)

**Problem.** An omnichannel lifestyle retailer (web, app, stores; 15 US states) grows through acquisition but does not know which customers create value or how to turn one-time buyers into repeat buyers.

**Data** (2022–2025)

| File | Rows | Contents |
|---|---:|---|
| `customers.csv` | 100,000 | Demographics, geography, acquisition channel, loyalty |
| `transactions.csv` | 714,368 | Order lines: time, channel, product, quantity, price, discount |
| `products.csv` | 1,200 | Category, brand, list price, unit cost |

**Analysis**

1. Data quality: duplicate order lines, missing demographics, bulk-order outliers.
2. Statistics: chi-square, Kruskal-Wallis and Mann-Whitney tests with effect sizes; Lorenz curve and Gini.
3. Segmentation: RFM scoring; K-Means with PCA, checked against Ward hierarchical clustering and DBSCAN.
4. Behaviour: cohort retention, purchase-journey Sankey, Apriori market-basket rules and affinity network.
5. Model: probability of buying again within 180 days, tested on a later time window.

**Key results**

| Measure | Value |
|---|---|
| 2025 revenue / active customers / average order value | $7.7M / 37,606 / $57.49 |
| Customers who bought only once | 40.6% |
| Champions segment | 19.7% of customers, 56.8% of revenue |
| Repeat-purchase model (out of time) | AUC 0.923, against 0.910 for a simple recency rule |
| Strongest product pair | Tea → Mugs (lift 5.0, confidence 68%) |
| Not supported | Order value does not differ by sales channel |

**Recommendations.** Win the second purchase; protect Champions; win back 4,148 lapsed high-value buyers; bundle high-affinity products. Scenario value: **$161.6K gross margin a year** (range $78.9K–$261.9K).

<img src="docs/images/01_rfm_matrix.png" alt="RFM matrix showing customers and revenue share" width="800">

---

## 02 · Marketing Analytics

📓 [`Marketing_Analytics.ipynb`](02_Marketing_Analytics/Marketing_Analytics.ipynb)

**Problem.** Each ad platform claims its own revenue. The business needs an independent estimate of what each of eight channels adds, and a defensible budget.

**Data** (2022–2025, 8 regions)

| File | Rows | Contents |
|---|---:|---|
| `advertising_spend.csv` | 281,354 | Daily spend by region, channel, campaign |
| `channel_performance.csv` | 280,512 | Impressions, clicks, leads, conversions, platform-claimed revenue |
| `sales.csv` | 140,256 | Daily sales by region, category, sales channel |
| `marketing_campaigns.csv` | 3,456 | Objective, audience, format, budget |

**Analysis**

1. Cleaning: duplicate spend records and 60 ten-times keying errors detected and corrected.
2. Delivery KPIs: CPM, CTR, CPC, conversion rate, cost per acquisition.
3. **Marketing mix model** on a week × region panel with region and week fixed effects, adstock (carry-over), Hill saturation curves and non-negative ridge regression. OLS, Ridge and Lasso compared.
4. Validation: 26-week holdout, residual diagnostics, block-bootstrap intervals.
5. Budget optimisation within ±40% of current spend.

**Key results**

| Measure | Value |
|---|---|
| Media spend / modelled incremental revenue | $188.3M / $560.8M (14.1% of sales) |
| Blended incremental ROAS | 2.98x |
| Holdout error (MAPE) | 1.73% (1.92% without media) |
| Optimised flat budget | +$3.6M revenue, +$1.6M gross margin a year (45% margin assumed) |
| Raise / reduce | Paid Search, Affiliate, YouTube, Email / Display, Paid Social, TV |

> [!WARNING]
> The audit against the true simulated effects shows rank correlation 0.95 and 7 of 8 channels inside their 90% intervals, **but YouTube (5.3x estimated, 2.9x true) and Email (15.8x vs 7.3x) are badly overestimated**, and the optimised mix raises both. Test before moving budget.

<img src="docs/images/02_saturation_curves.png" alt="Saturation curves for eight marketing channels" width="800">

---

## 03 · Predictive Analytics

📓 [`Predictive_Analytics.ipynb`](03_Predictive_Analytics/Predictive_Analytics.ipynb)

**Problem.** A retailer plans demand in spreadsheets, causing stock-outs during promotions and excess stock elsewhere.

**Data**

| File | Rows | Contents |
|---|---:|---|
| `historical_sales.csv` | 585,569 | Daily sales, 10 stores × 40 products, 2022–2025; price, promotion, holiday, temperature, stock-out |
| `customer_features.csv` | 120,000 | Customer snapshot with purchase outcome in the next 90 days |
| `product_features.csv` | 40 | Category, price, cost, lead time, shelf life |

**Analysis**

1. Leakage control: 28-day forecast horizon, so every sales-history feature is lagged at least 28 days.
2. Models: seasonal-naive baselines, linear regression, random forest, gradient boosting, XGBoost, tuned LightGBM.
3. Time series: dynamic-regression SARIMA and Prophet for weekly revenue.
4. Explainability: SHAP summary and dependence plots.
5. Inventory: quantile forecasts, safety stock and reorder points.
6. Customer purchase propensity (logistic regression, LightGBM).

**Key results**

| Measure | Value |
|---|---|
| Error at store × product × day (WAPE) | 17.0%, 34.3% better than the same-weekday average |
| Forecast bias | -0.58% |
| Revenue forecast, next 26 weeks | $15.7M, +6.2% year on year |
| 95% quantile forecast coverage | 94.9% |
| Stock-out rate, promotion vs normal days | 4.2% vs 1.2% |
| Purchase propensity | AUC 0.876 |

**Recommendations.** Automate replenishment with error-based safety stock, lock promotion calendars early and monitor accuracy weekly.

<img src="docs/images/03_shap_summary.png" alt="SHAP summary of demand drivers" width="700">

---

## 04 · Customer Lifetime Value

📓 [`CLV_Analytics.ipynb`](04_Customer_Lifetime_Value/CLV_Analytics.ipynb)

**Problem.** Acquisition budgets are set on first-order revenue while paid-media costs rise. Which customers pay back, and how fast?

**Data**

| File | Rows | Contents |
|---|---:|---|
| `customer_transactions.csv` | 488,308 | Revenue, discounts, costs, returns (2022–2025) |
| `customer_profiles.csv` | 100,000 | Acquisition date and channel, plan, demographics |
| `acquisition_costs.csv` | 288 | Monthly acquisition cost by channel |
| `real_uci_online_retail_II.csv` | 1,067,371 | **Real** UK retail transactions, 2009–2011 |

**Analysis**

1. **BG/NBD** (purchase frequency) and **Gamma-Gamma** (order value) models, implemented with SciPy.
2. Calibration to end-2024, tested on all of 2025, against naive extrapolation and LightGBM.
3. Survival analysis: Kaplan-Meier curves and Cox regression.
4. Discounted cash-flow CLV (12, 24, 36 months; 10% discount rate).
5. Cohort value, revenue retention, CLV / CAC and payback by channel.
6. The same method re-run on the real dataset.

**Key results**

| Measure | Value |
|---|---|
| Average 36-month CLV / acquisition cost | $164 / $38.36 = 4.3x |
| Best and weakest channel | Organic 13.4x; Paid Social 2.5x (7-month payback) |
| Purchase model on 2025 holdout | Error (MAE) 1.09 vs 1.93 naive; total bias +1.4% |
| **Real-data check** | Total bias -1.6%, rank correlation 0.63 |
| Top 5% of customers | 29.4% of lifetime value |
| Not supported | Plus-plan members do not survive reliably longer |

**Recommendations.** Set channel-specific acquisition ceilings, shift spend gradually from Paid Social to Referral and protect 6,761 high-value customers showing signs of dropout.

<img src="docs/images/04_holdout_validation.png" alt="Predicted versus actual purchases on the holdout year" width="800">

---

## 05 · Churn Analytics

📓 [`Churn_Analytics.ipynb`](05_Churn_Analytics/Churn_Analytics.ipynb)

**Problem.** A subscription business sends retention offers broadly. Who is likely to cancel, why, and whom does an offer actually change?

**Data** (2022–2025, 30,000 subscribers)

| File | Rows | Contents |
|---|---:|---|
| `customer_activity.csv` | 838,153 | Monthly logins, usage, tickets, complaints, late payments |
| `subscription_history.csv` | 931,458 | Billing, upgrades, price changes, cancellations, randomised offers |
| `customer_profiles.csv` | 30,000 | Contract, plan, payment method, demographics |

**Analysis**

1. Point-in-time snapshots: features use only the past; the label is cancellation in the next 90 days.
2. Class imbalance: no resampling, class weights and SMOTE compared.
3. Logistic regression, random forest, XGBoost, tuned LightGBM; probability calibration.
4. Survival analysis, SHAP explanations, contact threshold chosen by expected value.
5. **Uplift modelling** on three randomised retention-offer waves.

**Key results**

| Measure | Value |
|---|---|
| Monthly churn, 2025 | 0.96% |
| Out-of-time AUC | 0.796 |
| Precision / recall at the contact threshold | 8.9% / 53.2% |
| Offer effect on 90-day churn | -1.85 points (95% CI -2.33 to -1.37) |
| Complaint month vs other months | 3.6x the cancellation rate |
| Campaign value per cycle | $21.6K net (measured effect), $12.5K (planning assumption) |

> [!NOTE]
> Churn is hard to predict here: most flagged customers would not have cancelled. The uplift model did **not** beat simple risk ranking, so targeting by uplift is not yet recommended.

<img src="docs/images/05_risk_heatmaps.png" alt="Churn risk and revenue at risk heatmaps" width="800">

---

## 06 · Media Analytics

📓 [`Media_Analytics.ipynb`](06_Media_Analytics/Media_Analytics.ipynb)

**Problem.** Different attribution rules produce different "winners". How sensitive is channel credit to the method, and what has actually been proven?

**Data** (2023–2025, 8 channels)

| File | Rows | Contents |
|---|---:|---|
| `media_touchpoints.csv` | 547,750 | Journey touchpoints (a 2% tracked sample) |
| `conversions.csv` | 220,000 | Journey outcomes and revenue |
| `media_spend.csv`, `impressions.csv`, `clicks.csv` | 140,288 each | Daily delivery by region, tactic, device |
| `geo_experiment.csv` | 1,040 | Randomised market holdout for Meta |

**Analysis**

1. Delivery and journey funnels; first-three-touch Sankey; cross-channel heatmaps.
2. Six attribution methods: first touch, last touch, linear, time decay, position based, **Markov chain removal effect**.
3. Bootstrap and year-on-year stability checks.
4. **Difference-in-differences** on the geo holdout, with parallel-trend and placebo tests.

**Key results**

| Measure | Value |
|---|---|
| Multi-channel journeys | 57.4% |
| Upper-funnel credit, Markov vs last touch | +51% |
| Meta share of conversions: attribution rules | 13.5% – 24.9% |
| Meta share of conversions: **experiment** | **12.5%** (true simulated value 12.8%) |
| Meta incremental cost per conversion / ROAS | $16 / 5.0x |

> [!NOTE]
> A pre-period placebo test falls below p = 0.05. The notebook flags it: chance is the likeliest explanation for a randomised design, but the test should be repeated before large budget moves.

<img src="docs/images/06_attribution_vs_last_touch.png" alt="Attribution credit relative to last touch" width="650">

---

## 07 · Pricing Analytics

📓 [`Pricing_Analytics.ipynb`](07_Pricing_Analytics/Pricing_Analytics.ipynb)

**Problem.** Prices follow cost-plus habits and competitor reaction. How sensitive is demand, and do promotions make money?

**Data** (208 weeks; 80 products, 6 regions, 3 shopper segments)

| File | Rows | Contents |
|---|---:|---|
| `sales_transactions.csv` | 300,119 | Weekly units and price by segment |
| `competitor_prices.csv` | 299,520 | Three competitors |
| `product_prices.csv` | 99,840 | Regular and selling price, discount, unit cost |
| `promotions.csv` | 10,819 | Mechanic, depth, cost |

**Analysis**

1. Pooled, fixed-effects and **two-stage least squares** elasticities (unit cost as instrument) to remove pricing bias.
2. Product × segment elasticities with empirical-Bayes shrinkage; cross-price and competitor elasticities.
3. Holdout validation, promotion profit and loss, price optimisation with competitive guardrails.

**Key results**

| Measure | Value |
|---|---|
| Elasticity: naive / fixed effects / 2SLS | -0.10 / -1.50 / -1.91 |
| By segment | Value -2.52, Premium -1.21 |
| Holdout error with vs without price | 18.2% vs 22.2% WAPE |
| Estimates vs true simulated elasticities | Correlation 0.97 |
| Promotion events that lose money | 93% |
| Price-change opportunity | $297K – $594K gross profit a year |

> [!WARNING]
> The recommended price changes raise profit but **reduce revenue by about $844K a year**, and 67% of them stop at the +10% limit. Pilot in control-matched regions first.

<img src="docs/images/07_price_elasticity.png" alt="Price elasticity by category, segment and region" width="800">

---

## 08 · Brand Analytics

📓 [`Brand_Analytics.ipynb`](08_Brand_Analytics/Brand_Analytics.ipynb)

**Problem.** Leadership sees anecdotes but cannot measure brand health for *Verdant*, a fictional audio and wearables brand, against three competitors.

**Data** (2023–2025)

| File | Rows | Contents |
|---|---:|---|
| `brand_mentions.csv` | 200,000 | News, blog, forum mentions |
| `social_media_posts.csv` | 150,900 | Posts with engagement |
| `customer_reviews.csv` | 120,360 | Text and star rating |
| `survey_responses.csv` | 100,000 | Weighted quarterly brand tracker |

**Analysis**

1. Sentiment: word list, TF-IDF with logistic regression, and word embeddings compared.
2. Aspect-based sentiment, NMF topic modelling, word clouds, dictionary-based entity recognition.
3. Share of voice, engagement, awareness-to-preference funnel, perception map, preference drivers.
4. Difference-in-differences estimate of a 2024 firmware incident.

**Key results**

| Measure | Value |
|---|---|
| 2025 share of voice / net sentiment / preference | 31.7% / +25.7 / 37.5% |
| Firmware incident | Net sentiment +20 → +3 |
| Main weakness / strengths | Battery / Sound, Comfort |
| Sentiment classifier (macro-F1) | 0.80, against 0.62 for a word list; 0.72 on unseen text |
| Preference drivers, strongest first | Quality, trust, value, innovation, style |

No sales data exists in this project, so revenue impact is shown only as a clearly labelled illustration. The review text is templated, so text-model accuracy is optimistic.

<img src="docs/images/08_aspect_sentiment.png" alt="Aspect-based sentiment by brand" width="750">

---

## 09 · Experimentation and Causal Analytics

📓 [`Experimentation_Analytics.ipynb`](09_Experimentation/Experimentation_Analytics.ipynb)

**Problem.** Dashboards compare people who used a feature with people who did not. Did each intervention *cause* value?

| Study | Design | Question |
|---|---|---|
| EXP001 | Randomised A/B test | Does a 10% checkout discount add profit? |
| EXP002 | Self-selected opt-in | What does a loyalty app add? |
| EXP003 | Market rollout | Did free shipping raise revenue? |

**Data:** `experiment_assignments.csv` (270,490), `control_group.csv` (147,465), `treatment_group.csv` (122,535), `conversion_events.csv` (169,946).

**Analysis**

1. Validity: contamination removal, sample-ratio mismatch, covariate balance.
2. Power and sample size, z / chi-square / t tests, CUPED, sequential monitoring, multiple-testing correction.
3. Uplift modelling and targeting-policy value.
4. Propensity-score matching, difference-in-differences, state-space counterfactual.

**Key results**

| Measure | Value |
|---|---|
| Conversion lift | +1.44 points (95% CI 1.17 – 1.70) |
| Gross margin per user | **-$0.20** (incentive ROI -39%) |
| Segment effects | New +2.23, Returning +1.53, Loyal -0.23 points |
| Best tested policy | New users only: $41.8K a year (range $1.2K – $82.4K, hypothetical) |
| App effect: naive / matched / true | $20.15 / $11.20 / $6.00 |
| Free shipping | +9.7% revenue (true +7.5%) |

**Lesson.** Statistical significance is not commercial success, and matching cannot remove what was never measured.

<img src="docs/images/09_margin_effect_by_segment.png" alt="Margin effect by customer segment and device" width="550">

---

## 10 · Recommendation Analytics

📓 [`Recommendation_Analytics.ipynb`](10_Recommendation_Analytics/Recommendation_Analytics.ipynb)

**Problem.** Every shopper sees the same best-sellers and most of the catalogue is never shown.

**Data** (2023–2025; 30,000 customers, 3,000 products)

| File | Rows | Contents |
|---|---:|---|
| `customer_interactions.csv` | 621,240 | Views, wishlist, add to cart |
| `purchase_history.csv` | 116,851 | Purchases |
| `product_ratings.csv` | 98,167 | Star ratings |
| `product_catalog.csv` | 3,000 | Category, brand, price tier, description |

**Analysis**

1. Time-based split: train, tune on one quarter, test once on the next (7,338 customers).
2. Popularity, user and item collaborative filtering, SVD, implicit ALS, content-based and hybrid.
3. Precision, recall, MAP, NDCG, coverage, diversity and popularity bias; cold-start handling.
4. Personalised examples with reasons, product similarity map and network.

**Results on the test quarter**

| Model | NDCG@10 | Catalogue coverage |
|---|---:|---:|
| **Hybrid** | **0.161** | 15.4% |
| Implicit ALS | 0.159 | 9.7% |
| User-based CF | 0.156 | 39.2% |
| Item-based CF | 0.140 | 33.1% |
| SVD | 0.136 | 11.1% |
| Popularity | 0.060 | 0.5% |
| Content-based | 0.030 | 99.6% |

The hybrid beats popularity by 166% but is **not significantly better than implicit ALS alone**. For new products, content-based hit rate is 49.5% against 27.7% for random choice. Revenue impact ($7K – $70K a year) is hypothetical until A/B tested.

<img src="docs/images/10_model_scorecard.png" alt="Recommendation model scorecard" width="750">

---

## Getting started

**Requirements:** Python 3.14 (the tested version), about 16 GB RAM (tested), about 2 GB of free disk.

```bash
git clone <your-repository-url>
cd <repository-folder>
python -m venv .venv
```

Activate the environment:

```bash
# Windows (Command Prompt or PowerShell)
.venv\Scripts\activate

# macOS / Linux (not tested)
source .venv/bin/activate
```

Install, generate the data and run everything:

```bash
pip install -r requirements.txt
python run_all.py --data
```

| Command | What it does |
|---|---|
| `python run_all.py` | Execute all ten notebooks |
| `python run_all.py --data` | Regenerate the CSV files, then execute |
| `python run_all.py --only 01 07` | Run selected projects |

A full run takes about 10–13 minutes on 8 logical processors. To read or edit notebooks interactively, use VS Code with the Jupyter extension, or `pip install jupyterlab` and run `jupyter lab`.

**About the CSV files.** They total about 650 MB and may not be included in the repository. `--data` recreates the synthetic ones. The real UCI file cannot be generated: see [provenance](#data-provenance-and-quality). Without it, Project 04 skips its real-data appendix.

## Repository structure

```text
.
├── 01_Customer_Analytics/
│   ├── Customer_Analytics.ipynb    # executed notebook
│   ├── generate_data.py            # seeded data generator
│   ├── data_dictionary.csv         # column, type, definition, unit, provenance
│   ├── *.csv                       # datasets
│   └── models/                     # saved models (created on run)
├── 02_Marketing_Analytics/  …  10_Recommendation_Analytics/
├── docs/images/                    # charts used in this README
├── requirements.txt
├── run_all.py
└── README.md
```

Some projects also have a `_ground_truth/` folder holding the true simulated effects. It is used only to audit results, never to fit models.

## Data, provenance and quality

- **Synthetic data** is generated by each `generate_data.py` with fixed seeds, using business logic such as seasonality, customer heterogeneity, advertising carry-over, price response and intent-driven behaviour. Regenerating on the test machine gave byte-identical CSV files.
- **Quality problems are injected on purpose** (duplicates, missing values, entry errors, outliers, contaminated test users) and handled in Section 9 of each notebook.
- **Scale:** about 8.6 million rows in total. Most main tables hold 100,000 or more; reference tables are naturally smaller.
- **Real data:** `04_Customer_Lifetime_Value/real_uci_online_retail_II.csv`. Chen, D. (2019). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted from Excel to CSV with values unchanged.
  To rebuild it, download from the [UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii), extract `online_retail_II.xlsx` into `../_downloads/uci_online_retail_ii/x/` (beside the repository folder) and run `python run_all.py --data --only 04`.

## Tools and methods

| Area | Libraries and methods |
|---|---|
| Data | pandas, NumPy, SciPy |
| Machine learning | scikit-learn, XGBoost, LightGBM, imbalanced-learn, SHAP |
| Statistics and causal | statsmodels (regression, SARIMA, survival, state space), two-stage least squares, difference-in-differences, propensity matching |
| Forecasting | statsmodels, Prophet |
| Text and networks | scikit-learn TF-IDF and NMF, word embeddings, wordcloud, NetworkX, mlxtend |
| Visualisation | Plotly, Matplotlib, Seaborn, missingno |

Written from first principles: BG/NBD, Gamma-Gamma, Markov attribution, implicit ALS and PPMI-SVD embeddings. Dictionary-based entity recognition is used instead of a statistical NER model, and no transformer models are used.

## Limitations

- All business results come from simulated data and should not be generalised.
- Marketing mix modelling and attribution are observational. Only the randomised analyses (parts of 05, 06 and 09) support causal claims without strong assumptions.
- Scenario values depend on stated assumptions (response rates, margins, costs) and are not measured results.
- Offline recommendation metrics do not measure the effect of showing recommendations.
- Interactive Plotly charts need an internet connection and **do not appear in GitHub's notebook preview**; clone the repository to see them.
- Section 1 of each notebook is a copy of the summary taken at build time. If you change data or code, rely on the freshly computed summary in Section 21 and review the commentary.
- Load `.joblib` model files only from sources you trust.

Each notebook lists its own limitations in Section 20.
