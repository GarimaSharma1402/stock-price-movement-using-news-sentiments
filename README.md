# Stock price movement using news sentiment

This repository contains data preparation, exploratory model training and a
[public retrospective dashboard](https://garimasharma1402.github.io/stock-price-movement-using-news-sentiments/).
It does not provide live forecasts.

## Milestone 1: experiment

- **Universe:** 50 NSE stocks from the
  [Nifty 50 constituents list](https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv)
  retrieved on 28 November 2026, fixed in `stock_news/spec.py`. This is a
  reproducible snapshot, not an automatically updated index. Current
  constituents may not have been index members throughout the historical
  window; using them for past evaluation introduces selection/survivorship
  bias. Review ticker changes and historical availability for each stock.
- **Price window:** two calendar years through the current date, inclusive, in
  `Asia/Kolkata`. It is recalculated at each run; on February 29, the start is
  February 28 two years earlier. News is restricted to what Yahoo's recent
  feed returns within this price window, which varies by ticker and over time.
  Save the inputs and dates with each experiment so results can be reproduced.
- **Prediction time:** after the 15:30 IST regular NSE close on each trading
  day, once that day's close is available. Use headlines published strictly
  before 15:30 IST; news at or after the cutoff becomes eligible for the next
  trading session, including across weekends and holidays. Special sessions,
  early closes and data-publication delays need an exchange calendar and
  explicit handling in the ingestion stage. The exploratory archive path below
  also waits until the final close is available, even on special sessions.
- **Target:** next available trading session's close-to-close return,
  `(next_close - current_close) / current_close`. Up is greater than 0.5%,
  Down less than -0.5%, and Neutral includes both boundaries. The last session
  cannot be labeled until the next session's close exists. For the preliminary
  price-only dataset, transitions with reported dividends or splits and
  feature windows containing those actions are excluded.
- **Price source:** Yahoo Finance via the unofficial `yfinance` library.
  The probe uses `auto_adjust=False`, which returns Yahoo split-adjusted OHLC
  and a separate `Adj Close` that also incorporates dividends, according to
  [yfinance's adjustment documentation](https://ranaroussi.github.io/yfinance/advanced/price_adjustment.html).
  Check Yahoo's terms and suitability for the eventual demo.
- **News source:** Yahoo Finance via `yfinance` for the same NSE tickers.
  Yahoo's
  [yfinance news method](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_news.html)
  documents latest news, not a date-filtered historical archive. News may be
  sparse, incomplete, duplicated, revised, or unrelated to the selected stock.
  Publication timestamps alone do not prove when a headline became available
  to the feed. Review matching and point-in-time limitations before training.

The cutoff/target is a research prediction definition, not an executable
trading strategy: the final closing price might not be available at 15:30.

## Setup and checks

Python 3.12 is recommended. From PowerShell in the repository:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m stock_news
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m stock_news --check-prices
.\.venv\Scripts\python -m stock_news --check-news
.\.venv\Scripts\python -m stock_news.ingest
```

## Local ingestion

Each run creates a new, timestamped directory under `data/` (ignored by Git).
`raw/` stores the complete `yfinance` price DataFrame as returned, including
corporate-action columns, and the returned news items as JSON; these are
library-level responses, not raw HTTP responses. `clean/` stores per-ticker
price and headline CSV files. `manifest.json` records versions, retrieval
times, date window, row counts, exclusions, and completion status. An
interrupted or failed run remains marked `incomplete`; do not use it as a
complete dataset. Existing snapshots are not overwritten. Use `--output` to
choose a different parent directory, and keep snapshots private unless their
use and redistribution are permitted. A run requires valid price responses for
all configured tickers; provider errors or missing prices stop the run. Empty
news feeds are recorded and reported as warnings, not treated as neutral news.

Price rows are sorted by local trading date; malformed, missing, nonpositive
or inconsistent OHLC/adjusted-close values and negative volume are excluded,
not filled. Duplicate dates fail the run. Today's bar is excluded even after
the close, because availability and finality are not guaranteed. Yahoo's
split-adjusted OHLC and dividend-adjusted close are retained separately.

News cleaning preserves the headline, article ID, and timezone-aware
publication timestamps in UTC and IST; it normalizes whitespace and removes
invalid, duplicate, future-dated, and out-of-window entries. The
`eligible_session` field uses observed price-session dates and a strict 15:30
IST cutoff: a headline at or after the cutoff maps to the next observed
session. News before the first or after the final observed cutoff remains
unassigned. This is provisional, not an official NSE calendar: missing sessions,
special/early-close sessions and incomplete price rows must be resolved before
training. Session mapping uses raw observed price dates even if a price row is
later rejected, so a failed price row is not silently treated as a holiday.

The news check requests up to 100 recent items per ticker and reports usable
headlines and observed local-date ranges. An empty feed for any stock fails the
check; a result at the requested limit may omit older items. These are sample
counts, not proof of complete coverage or sufficient training data. Dates with
no returned headlines must not automatically be treated as days with no news.
Capture a permitted snapshot for reproducibility and evaluate how many trading
days have usable headlines before deciding whether model training is viable.
Check Yahoo's terms before use or public redistribution; the
[yfinance documentation](https://ranaroussi.github.io/yfinance/) describes the
Yahoo Finance API as intended for personal use.

## Price features and chronological splits

After creating a complete snapshot, pass its actual directory to:

```powershell
.\.venv\Scripts\python -m stock_news.features --snapshot 'data\YOUR_SNAPSHOT_DIRECTORY'
```

The command writes a new directory under `data/features/` with `train.csv`,
`validation.csv`, `test.csv`, and a manifest containing input hashes, split
dates, counts, and feature names. The snapshot is not modified. Inputs are
price-only: one-, five-, and 20-session returns, five- and 20-session return
volatility, close relative to five- and 20-session moving averages, and volume
relative to its 20-session mean. Each uses only the current and preceding
sessions. No scaling is fitted; later training must fit all preprocessing on
the training split only.

Labels use the next observed session's Yahoo `Close`, with the +/-0.5%
threshold described above. Days preceding a reported dividend or split are
excluded because their labels depend on an action-affected transition. Feature
windows containing a reported corporate action are also excluded. This filter
uses the next session's action information to decide which historical rows are
evaluated, not as a feature, and may bias the evaluation toward quieter days.
The last available session has no label.

Split boundaries are selected once across all tickers using the union of
observed session dates: 70% training, 15% validation, 15% test, before feature
warmup and exclusions. Boundary rows whose target falls in the next split are
purged. Historical feature lookbacks may cross an earlier boundary, but features
never use later prices. Different first and last dates are allowed, for example
for a newer listing. The loader fails if a ticker has rejected raw prices or
is missing an observed session between its first and last dates. It also checks
each history for two known special sessions: [1 February 2026](https://nsearchives.nseindia.com/content/circulars/CMTR72349.pdf)
and [8 November 2026](https://nsearchives.nseindia.com/content/circulars/CMTR76941.pdf).
It also rejects bars on the [15 January 2026 NSE holiday](https://nsearchives.nseindia.com/content/circulars/CMTR72260.pdf).
The feature loader rejects zero-volume bars because a bar without trades does
not establish a usable traded close; it does not fill or silently drop them.
The check is **not a complete NSE calendar** and cannot detect other sessions
missing for all tickers. The 8 November afternoon session's closing auction
ran beyond 15:30, so even a snapshot containing it is rejected until special-session prediction
times and news cutoffs are implemented.
Yahoo's historical point-in-time availability and actual adjustment behavior
for these stocks remain unverified.
Results are preliminary until those issues are checked; a returned news
publication date alone also does not establish historical feed availability.
The snapshot manifest determines its ticker universe, so older three-stock
snapshots can still be processed after the configured universe changes.

The original 50-stock snapshot omitted both special sessions for every ticker.
NSE's official daily bhavcopies contain an EQ-series row for all 50 symbols on
each date, but have not been reconciled with Yahoo's split adjustments, volume,
corporate actions, and ticker histories. Do not splice them in without that
verification. NSE's [data policy](https://www.nse.in/static/market-data/nse-data-policy)
restricts redistribution for subscribers except as agreed; check the terms
applicable to this use. The attempted NSE corporate-action API returned 403,
so corporate actions remain unverified independently. The known-session check
now stops feature builds on the original snapshot; old feature datasets lack
the check and training rejects them until rebuilt from corrected inputs.

### Acquired exchange-derived research data

The local `data/external/tejhq-ccf9bec4/` directory contains a pinned snapshot
of [TejHQ Indian Markets](https://huggingface.co/datasets/tejhq/indian-markets)
at revision `ccf9bec4e3f4146e43c5e98443fb2696287ddd3b`: NSE raw-price,
corporate-action and symbol-history Parquet files for the relevant years,
official special-session bhavcopies, and official holiday/session circulars.
Its `manifest.json` records sources, SHA-256 hashes and audit results. Parquet
inspection requires a separate Parquet reader such as `pyarrow`.

All downloaded Parquet hashes match the pinned provider metadata. For both
2026 special sessions, all 50 EQ symbols' OHLC, previous close, volume and
ISIN match the official bhavcopies. The archive has 496 observed EQ dates
in the original window; this is a dataset-derived date list, **not an
independently verified complete calendar**. Yahoo instead includes a
zero-volume bar on the January holiday for all 50 symbols.

An exact current-symbol comparison of action dates found four events in the
NSE-derived data not represented by Yahoo dividend/split columns: ADANIENT
(2025-11-17), HINDUNILVR (2025-12-05), ITC (2025-01-06), and TMPV
(2025-10-14). This is not a full reconciliation: symbols and ISINs can change,
amounts and event types need review, and the derived feed can have errors or
omissions. The provider explicitly says it cannot grant rights on the
exchanges' behalf; check applicable rights before use or redistribution.
Do not treat the files as an automatically corrected training snapshot.

To repeat the calendar, ticker-lineage and corporate-action audit without
changing either source, install the current requirements and run:

```powershell
.\.venv\Scripts\python -m stock_news.reconcile --archive 'data\external\tejhq-ccf9bec4' --snapshot 'data\20261128T170202Z-82b7df27' --output 'data\external\reconciliation.json'
```

The output refuses to overwrite a file and is always marked `review_required`.
It verifies downloaded Parquet hashes and compares dates to the selected NSE
circulars above. In this window the resulting 496 expected dates match the
archive, but undiscovered amendments or special sessions remain possible.
Candidate symbol/ISIN lineages link ZOMATO to ETERNAL and TATAMOTORS to TMPV;
they are not independent proof of company identity or continuity after a
demerger. The audit flags date and dividend-amount differences, plus actions
such as rights and demergers that Yahoo's dividend/split columns do not capture.
Dividend amounts may differ because Yahoo adjusts historical amounts. Split
ratios, amount adjustment, corporate-action coverage and all source identities
still need review before using the result for training.

For the original snapshot, comparing the same next-session pairs yields 98
different Up/Down/Neutral labels out of 24,500 pairs; this includes legitimate
adjustment and corporate-action effects and is not a count of confirmed errors.
However, 49 Yahoo tickers have a zero-volume bar on 18 March 2025, and 48
labels for the preceding session differ from the exchange-derived data. Direct
NSE bhavcopies confirm different closes on that day for sampled stocks, and
also reveal differences on 2 May 2025. The zero-volume gate catches the
former; it does **not** establish the correctness of nonzero-volume bars.

For the acquired snapshot, the 50 candidate lineages have no overlapping
exchange-price dates. The audit reports 18 action discrepancies: four
rights/demerger events absent from Yahoo's dividend/split columns and 14
dividend amount differences. Seven of the latter match after dividing by
subsequent Yahoo split factors in the snapshot; this numerical match is not
proof that the remaining data are correct. Yahoo's TECHM close on 27 November
is approximately half the exchange-derived close; the archive also lists a
1:1 bonus dated 30 November, after the price window. The company
[announced that record date](https://insights.techmahindra.com/investors/intimation-record-date-issue-of-bonus-equity-shares.pdf)
on 23 November. The reason for Yahoo's adjustment has not been independently
confirmed. Do not mix the two price scales or use later action outcomes as
prediction-time information.

## FinBERT sentiment features

Use the **same snapshot** that produced the price features:

```powershell
.\.venv\Scripts\python -m stock_news.sentiment --snapshot 'data\YOUR_SNAPSHOT_DIRECTORY' --features 'data\features\YOUR_FEATURE_DIRECTORY'
```

The command downloads the pinned
[ProsusAI FinBERT model](https://huggingface.co/ProsusAI/finbert) on first use
(about 438 MB of weights), then runs inference locally on CPU; headlines are
not sent to an inference API. Model files are cached under `data/model-cache/`.
FinBERT weights are licensed **CC BY-NC-SA 4.0**; review the model card and
license before deploying or reusing the model. The pipeline requires the
packages in `requirements.txt` and may take several minutes.

Each headline receives positive, negative, and neutral probabilities. The
original text is passed to the tokenizer without removing stopwords or
punctuation; input is truncated to 512 tokens if necessary. Scores are
aggregated by ticker and eligible session as count, mean class probabilities,
mean polarity (positive minus negative), and population standard deviation of
polarity. All price rows and original chronological splits are preserved.
When no headline was returned for a row, count is zero and sentiment values
remain missing, **not neutral**. A zero count means only that this snapshot
contains no eligible headline, not that no news existed. Later modeling must
handle missing values using training-only preprocessing.

Outputs are stored in a new `data/sentiment/` directory: scored headlines,
daily aggregates, merged split CSVs and a manifest recording model revision,
input hashes, package versions, and coverage per split. News outside the
observed session range remains unassigned. Inspect coverage before training: the 50-stock sample snapshot has headlines
for only 131 of 14,215 training rows (0.92%). Yahoo's
recent feed is sparse, may contain unrelated articles, and cannot establish
whether older headlines were actually available at prediction time. Together
with the unverified NSE calendar and adjusted-price history, this prevents a
claim of a leakage-free historical experiment. Confirm data-use rights before
public deployment.

### Compare a financial-news model

The existing pipeline already uses FinBERT for headline sentiment. As an
alternative, rescore the same dataset locally with
[FinRoBERTa-Mendeley](https://huggingface.co/AurelPx/FinRoBERTa-Mendeley), a
financial-news sentiment model:

```powershell
.\.venv\Scripts\python -m stock_news.rescore_news --dataset 'data\sentiment\YOUR_FINBERT_DATASET'
.\.venv\Scripts\python -m stock_news.train --dataset 'data\sentiment\YOUR_RESCORING_OUTPUT'
```

The pinned model revision is downloaded on first use (about 328 MB). The
command keeps the same headlines, dates and price splits and writes a new
dataset, leaving FinBERT outputs unchanged. The model card lists an MIT
license; verify the model's training-data and publisher rights before
deployment. Its training-data dates and overlap with our news are unknown,
and its November 2025 release postdates some observations. Consequently this
is a retrospective, exploratory comparison, not a point-in-time backtest.
The model's headline-sentiment accuracy is not stock-direction accuracy.

### Optional historical news

[IN-FINews](https://doi.org/10.5281/zenodo.16991843), by Sayan Chakraborty,
Debaditya Barman and Abu Sufian, contains Indian financial articles dated
February-August 2025. Its Zenodo record lists the dataset as CC BY 4.0; this is
the depositor's license statement, not independent verification of the
underlying publishers' rights. Check those rights before redistribution or
public use. Download the original `IN-FINews Dataset.csv` from the record,
keep it under ignored `data/`, and run:

```powershell
.\.venv\Scripts\python -m stock_news.historical_news --dataset 'data\sentiment\YOUR_YAHOO_SENTIMENT_DIRECTORY' --corpus 'data\external\in-finews-16991843.csv'
```

The command verifies the published file checksum, matches configured company
names in titles, and runs the same pinned FinBERT revision locally. It excludes
the ambiguous names BSE and Eternal, but other matches may still be unrelated
or miss valid articles. The corpus contains **dates only**: no publication time
or timezone is invented. A headline is assigned to the first observed session
at least two calendar days after its date. This is a conservative delay, not
proof that the headline was available then, that its date was correct, or
that it was unrevised. Yahoo duplicates with the same ticker, title and date
are removed. The output is a new sentiment dataset; its manifest records the
dataset citation, file hashes, matching rules and coverage.

A second candidate, the [Six Year Indian Stock Market Dataset](https://huggingface.co/datasets/mveen3/Six_Year_Indian_Stock_Market_Dataset-News_and_Ticker)
(revision `7a03a7bd3cfe89da7788692a68045dd41a0a3236`), lists scraped news and
an MIT license. Bounded samples of its four raw news CSVs show `date`, `title`,
`news` and `url` columns; sampled dates have no time. The samples do not
establish full coverage, historical availability, or publisher rights. It is
not currently integrated or suitable as proof of a point-in-time news feed.

### Exploratory NSE-derived direction dataset

The Yahoo snapshot cannot pass the current session checks. For a retrospective
experiment, the audited archive and existing scored Yahoo plus IN-FINews
headlines can instead be used without mixing Yahoo prices with raw NSE-derived
prices:

```powershell
.\.venv\Scripts\python -m stock_news.exploratory --archive 'data\external\tejhq-ccf9bec4' --news 'data\sentiment\20261128T172157Z-9b508bcb'
.\.venv\Scripts\python -m stock_news.train --dataset 'data\exploratory\YOUR_RUN\sentiment'
```

The builder checks archive hashes and the selected calendar, aligns each
security to all expected sessions, and excludes missing/invalid bars, reported
action dates (from either source), previous-close inconsistencies, affected
target transitions and 21-session feature windows. It excludes tickers with
multiple candidate symbols or ISINs rather than guessing their lineage. It
reassigns news against the archive calendar using the strict 15:30 cutoff for
timestamped Yahoo headlines and the existing two-calendar-day delay for
date-only IN-FINews. Predictions are defined as no earlier than 15:30 and
only after the final close is available; actual historical availability is not
recorded. The output manifests record hashes, exclusions and coverage.

The first run included 45 tickers and excluded BAJFINANCE, ETERNAL, KOTAKBANK,
SHRIRAMFIN and TMPV pending identity review. Its selected combined Extra Trees
classifier achieved 35.6% validation and 35.4% test accuracy, versus 33.4%
test accuracy for the majority baseline. This test period was already inspected,
so neither result is independent validation. Only 580 of 12,753 training rows
had headlines; the archive calendar, actions, identities, news availability
and usage rights are not fully verified. These results are exploratory and
are not evidence of a deployable or 90%-accurate model.

## Exploratory model training

After building a merged sentiment dataset, run:

```powershell
.\.venv\Scripts\python -m stock_news.train --dataset 'data\sentiment\YOUR_SENTIMENT_DIRECTORY'
```

The command compares a majority-class baseline, logistic regression, extra
trees and histogram gradient boosting, using price-only and combined
price-plus-sentiment features. The tree models also use row-local momentum,
moving-average spread and volatility-change features derived from existing
price features. All candidates are
fitted only on the training dates for the seen companies. Twenty percent of
training tickers (at least one) are chosen deterministically by a seeded hash
and excluded from fitting. Validation and test metrics are reported for all
rows, seen companies, held-out companies, and rows with and without headlines.
The held-out tickers are exposed to model selection through their validation
labels, so the final test is on later dates for those same held-out companies,
not a completely new set of companies.

The model with the highest **overall validation accuracy** is selected before
test metrics are calculated; ties follow the candidate order. Macro F1 and
held-out-company metrics are also reported to expose class or company
imbalances. Test results are reported for all candidates for comparison, but
must not be used to select or tune a model. Median imputation,
missingness indicators, and standardization are fitted inside each pipeline
using only seen-company training rows. No ticker identifier is a model input.
At least three training tickers, all three classes in the fitted training rows,
both groups in validation and test, and some training news are required.

The run creates `data/models/` with `model.joblib` (the selected fitted
preprocessing and classifier pipeline) and `report.json` (input hashes,
software versions, selected features, company split, metrics and caveats).
The dataset and its referenced price-feature files must remain available and
unchanged when training. Only load a joblib file from a trusted source: loading
one can execute code. Use the recorded dependency versions when reloading it.

These are **exploratory research results, not deployable trading advice**.
The original 50-stock sample has very few training headlines; the news missingness
indicator can reflect when the feed was collected rather than when news existed.
The historical news feed's point-in-time availability, NSE calendar, Yahoo
adjustments, corporate-action filtering and constituent-selection bias remain
unresolved. A small validation difference does not establish that sentiment
improves prediction. The existing test period was already inspected during
earlier experiments and is no longer an untouched holdout. A fresh later
period is required for an independent assessment of these iterations.

## Interactive research dashboard

The static dashboard displays the saved classifier's retrospective predictions,
class probabilities, observed outcomes, raw close, sentiment, matched headlines
and evaluation metrics for eligible validation and previously inspected test
sessions. It does **not** make live predictions. The model was selected using
validation and the test period was already inspected. The 45 available tickers
exclude the five unresolved identity lineages; news matching and data
availability are unverified. Missing headlines are not neutral sentiment.

The existing export is `dashboard/results.json`. Preview the site locally:

```powershell
.\.venv\Scripts\python -m http.server 8765 --bind 127.0.0.1 --directory dashboard
```

Open `http://127.0.0.1:8765/` in a browser; press Ctrl+C in the terminal to
stop the server. Opening the HTML directly as a file will not reliably load
the JSON. To regenerate from a **trusted** local model and matching dataset:

```powershell
.\.venv\Scripts\python -m stock_news.dashboard_export --report 'data\models\20261128T184500Z-eb7f7fde\report.json' --output 'dashboard\results.next.json'
Move-Item -Force 'dashboard\results.next.json' 'dashboard\results.json'
```

The exporter checks the model, dataset, archive and news hashes and computes
probabilities with the saved preprocessing pipeline. Hashes detect mismatches,
not malicious files; never load an untrusted joblib model. The export contains
prices, derived predictions and headline text and will be **public** if
published. The user has indicated that public-use rights are confirmed; ensure
the relevant permissions, attribution, and license obligations cover the
specific prices, headlines, model and derived results before publishing.

### GitHub Pages

The included `.github/workflows/pages.yml` publishes only `dashboard/` on a
push to `main` or `finbert-traininng`, or via manual workflow dispatch. Commit
and push the dashboard files and workflow, then in the repository open
**Settings > Pages > Build and deployment** and select **GitHub Actions**.
If the initial run occurred before Pages was enabled, rerun the workflow from
the Actions tab. The deployment job provides the actual public URL. Verify
the loaded page and ticker/date selections from another device. The public
site was checked on 29 November 2026; it currently deploys from the
`finbert-traininng` branch.

### Legacy local results page

The demo is a static local report viewer, not a live forecasting UI. Generate a
new HTML file from an existing report and open it in a browser:

```powershell
.\.venv\Scripts\python -m stock_news.demo --report 'data\models\20261128T174928Z-b06195df\report.json' --output 'data\research-demo.html'
```

The command refuses to overwrite an existing file. It does not load the model,
publish data, or generate stock predictions. The displayed accuracy is
exploratory: the selected price-only Extra Trees model achieved approximately
35.5% validation accuracy and 36.0% on the already-inspected test split, whose
labels may be affected by the missing sessions.

## Prospective evaluation protocol

This is a plan, not an implemented daily prediction service. First obtain a
permitted, complete session calendar and reconcile prices and corporate
actions, including special sessions and their actual cutoff times. Obtain
timestamped news with documented availability and use rights; the current
Yahoo feed and date-only IN-FINews are insufficient to establish this. GDELT's
article-list API is limited to recent months; its historical archives require
separate extraction and do not by themselves establish headline rights.

After correcting data, choose and freeze the model, preprocessing, universe,
prediction time, target and evaluation procedure **before** collecting a new
period. For each eligible session after the previously inspected target period
(which ends 27 November 2026), save a timestamped immutable prediction,
input provenance and model hash before the next session's outcome exists.
Record every eligible prediction, including failures; do not filter later based
on outcomes. Once enough later outcomes have accrued, evaluate the frozen
predictions once with accuracy, macro F1, class counts and per-company results,
alongside a majority baseline. Report gaps and uncertainty; do not tune on
that evaluation. No such fresh evaluation or 90% result exists yet.

## Future shared model and UI

The saved classifier can in principle score another company using the same
features derived from its recent Yahoo price and news data. That requires
the same feature definitions and training-fitted preprocessing at inference,
enough historical prices, and explicit handling of missing news. Evaluate both
later dates and companies held out of training before claiming it generalizes
to unseen stocks. Yahoo ticker changes, availability, and terms also need
verification. Arbitrary-ticker inference and a live prediction API have not been implemented.
The interactive dashboard above is a precomputed historical demo only.

## Planned hosting

[GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)
can host a free static HTML/CSS/JavaScript demo. A project site can be
published from a repository branch or a GitHub Actions workflow. On GitHub
Free, the repository must be public. The site itself is public, and no secret
may be included in the published files. Published sites are limited to 1 GB,
with a soft bandwidth limit of 100 GB per month; see the
[official limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

Pages does not run a Python or Streamlit server. The current historical
dashboard is static and needs no Oracle VM. A future live-prediction service
would require an Oracle backend, verified inputs and a separately tested HTTPS
API. It has not been implemented; do not describe the current site as live.

### Oracle Cloud setup requirements

1. Create an [Oracle Cloud Free Tier account](https://www.oracle.com/cloud/free/).
   Oracle says most users need a phone number and a payment card for identity
   verification; a temporary authorization hold may occur. Select the home
   region carefully: Always Free VMs must be created there. Do not share login
   credentials, verification codes, payment details, or private SSH keys.
2. After signing in, use Oracle's
   [VM creation guide](https://docs.oracle.com/en-us/iaas/Content/GSG/Reference/overviewworkflow.htm)
   to create an **Always Free-eligible** Ubuntu instance. The intended shape is
   `VM.Standard.A1.Flex`, within the free tenancy's total of **2 OCPUs and
   12 GB RAM**, with a free-eligible boot volume. Confirm the console's cost
   estimate and account eligibility before creation; trial-credit resources
   are not necessarily Always Free. Capacity may be unavailable in the home
   region. Oracle may reclaim idle instances, so uninterrupted availability
   is not guaranteed. See [Always Free limits](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm).
3. In the console, open **Compute > Instances > Create instance** in the home
   region. Select an Always Free-eligible Ubuntu image and
   `VM.Standard.A1.Flex` shape, configure an eligible size within the tenancy's
   remaining allowance, select a VCN/subnet, and assign a public IPv4 address.
   The console may report insufficient capacity. Check the estimated cost and
   existing resource usage before creating anything.
4. Generate a dedicated SSH key locally if needed, and upload only its public
   `.pub` file in the instance wizard. Keep the private key on your computer.
   Restrict SSH ingress to your own
   IP where possible; expose only required web ports in both Oracle network
   rules and the VM firewall. The Pages site uses HTTPS, so the public API must
   also use HTTPS with a valid certificate; configure a domain, TLS, a reverse
   proxy, and CORS restricted to the site's origin when deploying the backend.
   Do not expose the Python application port or secrets directly.
5. Install and run the actual backend when it is implemented, test its ARM
   dependencies and memory requirements, and configure automatic service
   restarts and backups. Test the public Pages-to-API connection and provider
   access from the VM. Set up usage/budget alerts before creating resources,
   especially if upgrading beyond the free account.

The user has created an Oracle account; no VM, HTTPS endpoint or live backend
has been provisioned or tested for this repository. The user has confirmed
public-use rights; maintain the applicable permissions and license obligations
for future data and model updates.
