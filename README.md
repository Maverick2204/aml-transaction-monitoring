# AML transaction-monitoring pipeline

Compliance teams get buried in false AML alerts. This pipeline raises alerts on 5.08M synthetic bank transactions using SQL rules for structuring, rapid in/out movement and fan-in/fan-out. A LightGBM model with graph features then ranks those alerts, so investigators work the likely laundering first. Every alert in the queue shows which rule fired and which features pushed it up the queue.

**On held-out days the ranked queue is 97% precise in its top 100 alerts, up from 42% when ordered by rules alone. Reaching 80% of true alerts takes 78% fewer false alerts.**

```
HI-Small_Trans.csv ──► DuckDB (sql/01_load.sql)        5.08M txns, amounts normalised to USD
                       │
                       ▼
                  SQL rules (sql/02_rules.sql)         account-day alerts: structuring, rapid movement, fan-in, fan-out
                       │
                       ▼
            networkx graph features                    degree, 2-hop reach and flow, 2/3-cycles, SCC size (trailing 3 days)
                       │
                       ▼
          LightGBM ranking + SHAP reasons              trained Sept 1-6, evaluated Sept 7-10
                       │
                       ▼
   outputs/alert_queue.csv · outputs/alerts_by_pattern_daily.csv · outputs/metrics.json ──► Power BI
```

## Results

Test period: Sept 7–10, 2022. There are 51,527 rule alerts, of which 770 are true laundering account-days (a 1.5% base rate). The model never sees these days during training.

| Ranking of the same rule alerts | Precision@100 | Precision@500 | Precision@1000 | Average precision | False alerts to reach 80% recall |
|---|---|---|---|---|---|
| Rules only (rules fired, then $ moved) | 42% | 11.2% | 6.4% | 0.057 | 33,625 |
| Isolation Forest (unsupervised) | 51% | 18.0% | 12.2% | 0.112 | 29,897 |
| **LightGBM + graph features** | **97%** | **47.4%** | **28.8%** | **0.371** | **7,514 (−78%)** |

- **False alerts in the top 100** drop from 58 to 3, a 94.8% cut.
- **Ablations** (same split):
  - Without `ach_share`, precision@100 is 94% and average precision is 0.282.
  - Without graph features, average precision is 0.354, against 0.371 with them.
  - Graph features mainly help deeper in the queue.
- All numbers come from [outputs/metrics.json](outputs/metrics.json), produced by `python -m aml.pipeline`.

### Rules (Sept 1–10)

| Rule | Logic (per account per day) | Alerts | Hit rate |
|---|---|---|---|
| Structuring | ≥ 2 payments sent of $8,000–$9,999 (just under the $10k reporting limit) | 6,395 | 2.20% |
| Rapid movement | inflow ≥ $1k, and 80–110% of it sent out the same day | 18,900 | 1.14% |
| Fan-in | ≥ 3 distinct senders | 62,120 | 1.92% |
| Fan-out | ≥ 5 distinct receivers | 49,904 | 0.84% |

Together the rules raise 131,631 alerts over 10 days. At 1–2% precision, that is the alert flood investigators face, and it is why ranking matters.

### Alert queue

Each row of `outputs/alert_queue.csv` gives the rule that fired and the top features behind its score. The reasons are LightGBM's built-in SHAP contributions.

| rank | day | acct | rules_fired | top_features | score |
|---|---|---|---|---|---|
| 1 | 2022-09-10 | 0116715_80D41E7A0 | rapid_movement | ach_share=1 (+5.75); n_currencies=2 (+1.91); max_usd=1.641e+04 (+1.19) | 0.991 |
| 2 | 2022-09-07 | 0222_811D80C30 | fan_in | ach_share=0.875 (+4.34); n_currencies=2 (+1.41); g_in_deg=11 (+1.37) | 0.990 |
| 4 | 2022-09-10 | 021749_80154AAF0 | fan_out | ach_share=1 (+5.50); n_currencies=4 (+3.39); max_usd=1.985e+04 (+1.34) | 0.988 |

The Power BI report (alert volume by pattern, trend and hit rate, plus the investigator queue) is built from these CSVs. See [powerbi/README.md](powerbi/README.md) for the build steps and DAX measures.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# macOS only: LightGBM needs OpenMP ->  brew install libomp
mkdir -p data/raw   # put HI-Small_Trans.csv here (see Data)
.venv/bin/python -m aml.pipeline          # about 1 minute on a laptop
.venv/bin/python -m pytest tests          # rule, graph and metric self-checks on a planted toy dataset
```

## Data

[IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), file `HI-Small_Trans.csv`: 5,078,345 transactions, 5,177 of them labelled laundering. The data is synthetic; IBM generated it with labelled laundering patterns. It is not committed here. Download it from Kaggle, or from the [Hugging Face mirror](https://huggingface.co/datasets/bbfizp/AMLSim-HI-Small) (SHA-256 `b19d39f5…c5b040`). Larger files such as HI-Medium work through `--csv`.

## Design notes and limits

- **Alert unit.** An alert is one account on one day. It counts as a true alert when any of that day's transactions in or out of the account is labelled laundering.
- **Evaluation window.** Only Sept 1–10 are used. After Sept 10 the generator emits only a tail of 715 transactions, nearly all of them laundering, and including it would inflate every metric.
- **FX.** USD rates are derived from the data itself, as the median rate on cross-currency payments into USD.
- **Self-transfers.** These are dropped because they move no money between parties. This removes 11 of 5,177 laundering rows.
- **Rule recall.** The rules catch 24% of laundering account-days. The model only re-ranks rule alerts, so raising recall means adding or loosening rules, which the ranker then filters.
- **`ach_share` artifact.** In this dataset, ACH carries 87% of laundering. That is a known artifact of the synthetic data, hence the ablation above.
- **Shortcuts.**
  - Rapid movement uses calendar-day buckets, not a sliding 24-hour window.
  - Hub accounts expand only their first 500 neighbours for the 2-hop and cycle checks.
  - Both are marked `shortcut:` in the code.
