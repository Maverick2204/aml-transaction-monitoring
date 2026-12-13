-- Load the raw IBM AML CSV and normalise every amount to USD.
-- {csv} is substituted by aml/pipeline.py.

CREATE OR REPLACE TABLE tx_raw AS
SELECT
    row_number() OVER ()                         AS tx_id,
    CAST(ts AS TIMESTAMP)                        AS ts,
    from_bank, from_account, to_bank, to_account,
    amount_received, receiving_currency,
    amount_paid, payment_currency, payment_format,
    is_laundering
FROM read_csv('{csv}', header = true, timestampformat = '%Y/%m/%d %H:%M',
    names = ['ts', 'from_bank', 'from_account', 'to_bank', 'to_account',
             'amount_received', 'receiving_currency', 'amount_paid',
             'payment_currency', 'payment_format', 'is_laundering'],
    types = {'ts': 'TIMESTAMP', 'from_bank': 'VARCHAR', 'to_bank': 'VARCHAR',
             'amount_received': 'DOUBLE', 'amount_paid': 'DOUBLE',
             'is_laundering': 'INTEGER'});

-- FX rates derived from the data itself: median ratio on cross-currency payments into USD.
CREATE OR REPLACE TABLE fx AS
SELECT payment_currency AS currency, median(amount_received / amount_paid) AS usd_rate
FROM tx_raw
WHERE receiving_currency = 'US Dollar' AND payment_currency <> 'US Dollar' AND amount_paid > 0
GROUP BY 1
UNION ALL SELECT 'US Dollar', 1.0;

-- One row per money movement. Accounts are keyed by bank + account id.
CREATE OR REPLACE TABLE txn AS
SELECT
    t.tx_id, t.ts, CAST(t.ts AS DATE) AS day,
    t.from_bank || '_' || t.from_account AS src,
    t.to_bank   || '_' || t.to_account   AS dst,
    t.amount_paid * fx.usd_rate          AS usd,
    t.amount_paid, t.from_bank <> t.to_bank AS cross_bank,
    t.payment_format, t.payment_currency, t.is_laundering
FROM tx_raw t
JOIN fx ON fx.currency = t.payment_currency
-- self-transfers (e.g. Reinvestment) move no money between parties (drops 11 of 5,177 laundering rows)
WHERE t.from_bank || '_' || t.from_account <> t.to_bank || '_' || t.to_account;
