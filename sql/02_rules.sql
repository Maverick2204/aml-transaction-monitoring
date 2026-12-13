-- Detection rules. An alert is one account on one day where at least one rule fires.
-- {last_day} is substituted by aml/pipeline.py.

-- Account-day profile: each account's sent ("out") and received ("in") activity per day.
CREATE OR REPLACE TABLE acct_day AS
WITH legs AS (
    SELECT src AS acct, dst AS cpty, day, 'out' AS dir, usd, amount_paid,
           payment_format, payment_currency, cross_bank, is_laundering
    FROM txn
    UNION ALL
    SELECT dst, src, day, 'in', usd, amount_paid,
           payment_format, payment_currency, cross_bank, is_laundering
    FROM txn
)
SELECT
    acct, day,
    count(*) FILTER (dir = 'out')                                   AS out_n,
    count(*) FILTER (dir = 'in')                                    AS in_n,
    coalesce(sum(usd) FILTER (dir = 'out'), 0)                      AS out_usd,
    coalesce(sum(usd) FILTER (dir = 'in'), 0)                       AS in_usd,
    count(DISTINCT cpty) FILTER (dir = 'out')                       AS out_cpty,
    count(DISTINCT cpty) FILTER (dir = 'in')                        AS in_cpty,
    count(*) FILTER (dir = 'out' AND usd >= 8000 AND usd < 10000)   AS struct_n,
    max(usd)                                                        AS max_usd,
    avg((payment_format = 'ACH')::INT)                              AS ach_share,
    avg((payment_format = 'Cash')::INT)                             AS cash_share,
    avg((payment_format = 'Bitcoin')::INT)                          AS btc_share,
    avg(cross_bank::INT)                                            AS cross_bank_share,
    avg((amount_paid = round(amount_paid))::INT)                    AS round_share,
    count(DISTINCT payment_currency)                                AS n_currencies,
    max(is_laundering)                                              AS is_laundering  -- label, evaluation only
FROM legs
-- the data generator's tail (after Sept 10) is ~all laundering and would inflate every metric
WHERE day <= DATE '{last_day}'
GROUP BY acct, day;

CREATE OR REPLACE TABLE alerts AS
SELECT row_number() OVER (ORDER BY day, acct) AS alert_id, *
FROM (
    SELECT *,
        -- Structuring: 2+ payments sent just under the $10k currency-transaction-report limit
        struct_n >= 2                                                    AS r_structuring,
        -- Rapid movement: 80-110% of a >= $1k inflow leaves the account the same day
        -- shortcut: day buckets, not a sliding 24h window; switch to a ts range join if alerts straddle midnight
        in_usd >= 1000 AND out_usd BETWEEN 0.8 * in_usd AND 1.1 * in_usd AS r_rapid_movement,
        -- Fan-in: funds gathered from 3+ distinct senders in a day
        in_cpty >= 3                                                     AS r_fan_in,
        -- Fan-out: funds scattered to 5+ distinct receivers in a day
        out_cpty >= 5                                                    AS r_fan_out
    FROM acct_day
)
WHERE r_structuring OR r_rapid_movement OR r_fan_in OR r_fan_out;
