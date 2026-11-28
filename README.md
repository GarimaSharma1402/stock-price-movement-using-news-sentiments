# Stock price movement using news sentiment

This repository starts with the experiment definition and data feasibility
checks. It does not yet train a model or provide a deployed dashboard.

## Milestone 1: experiment

- **Universe:** Reliance Industries (`RELIANCE.NS`), TCS (`TCS.NS`), and
  Infosys (`INFY.NS`), using NSE prices.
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
  explicit handling in the ingestion stage.
- **Target:** next available trading session's close-to-close return,
  `(next_close - current_close) / current_close`. Up is greater than 0.5%,
  Down less than -0.5%, and Neutral includes both boundaries. The last session
  cannot be labeled until the next session's close exists. Decide and document
  corporate-action adjustments before training; avoid treating split-driven
  raw price changes as market movements.
- **Price source:** Yahoo Finance via the unofficial `yfinance` library.
  The probe requests unadjusted daily data for availability only. Check Yahoo's
  terms and suitability for the eventual demo.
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
use and redistribution are permitted.

Price rows are sorted by local trading date; malformed, missing, nonpositive
or inconsistent OHLC/adjusted-close values and negative volume are excluded,
not filled. Duplicate dates fail the run. Today's bar is excluded even after
the close, because availability and finality are not guaranteed. Unadjusted
OHLC and Yahoo's adjusted close are retained separately; the adjustment policy
for model labels remains to be decided.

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
The pipeline does not join features or assign labels yet.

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

## Planned hosting

[GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)
can host a free static HTML/CSS/JavaScript demo. A project site can be
published from a repository branch or a GitHub Actions workflow. On GitHub
Free, the repository must be public. The site itself is public, and no secret
may be included in the published files. Published sites are limited to 1 GB,
with a soft bandwidth limit of 100 GB per month; see the
[official limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

Pages does not run a Python or Streamlit server. The requested live-prediction
demo will use an Oracle Cloud Always Free VM for the Python backend. The VM
would fetch data and run inference; Pages would host a JavaScript UI. Training
and data preparation will happen separately. News and price freshness depend on
the provider and are not guaranteed to be real-time.

### Oracle Cloud setup requirements

1. Create an [Oracle Cloud Free Tier account](https:/www.oracle.com/cloud/free/).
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
3. Keep the SSH private key on your computer. Restrict SSH ingress to your own
   IP where possible; expose only required web ports in both Oracle network
   rules and the VM firewall. The Pages site uses HTTPS, so the public API must
   also use HTTPS with a valid certificate; configure a domain, TLS, a reverse
   proxy, and CORS restricted to the site's origin when deploying the backend.
   Do not expose the Python application port or secrets directly.
4. Install and run the actual backend when it is implemented, test its ARM
   dependencies and memory requirements, and configure automatic service
   restarts and backups. Test the public Pages-to-API connection and provider
   access from the VM. Set up usage/budget alerts before creating resources,
   especially if upgrading beyond the free account.

No Oracle account, VM, HTTPS endpoint, or backend has been provisioned or
tested for this repository. Yahoo's rights for publicly serving or
redistributing data remain unconfirmed; settle this before public deployment.
