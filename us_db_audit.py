"""Read-only completeness audit for us_market.db.

US-stock only. Opens the DuckDB file read-only, writes aggregate
statistics to JSON/Markdown, and never modifies the database,
the model, or the recommendation history.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone


def file_meta(path):
    if not os.path.exists(path):
        return {"exists": False}
    st = os.stat(path)
    return {
        "exists": True,
        "size_bytes": st.st_size,
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
    }


def scalar(conn, sql, params=None):
    row = conn.execute(sql, params or []).fetchone()
    return row[0] if row else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="us_market.db")
    parser.add_argument("--model", default="us_model_v2.pkl")
    parser.add_argument("--history", default="us_recommendation_history.csv")
    parser.add_argument("--out", default="us_db_audit_result")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            "db": file_meta(args.db),
            "model": file_meta(args.model),
            "history": file_meta(args.history),
        },
    }

    if not result["files"]["db"]["exists"]:
        result["error"] = "us_market.db not found (cache restore miss or evicted cache)"
        write_outputs(args.out, result)
        print(result["error"])
        return 0

    try:
        import duckdb
    except ImportError:
        result["error"] = "duckdb module is not installed"
        write_outputs(args.out, result)
        print(result["error"])
        return 1

    conn = duckdb.connect(args.db, read_only=True)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY table_name"
        ).fetchall()]
        result["tables"] = tables
        result["table_rows"] = {
            t: scalar(conn, f'SELECT COUNT(*) FROM "{t}"') for t in tables
        }

        if "prices" in tables:
            result["prices"] = audit_prices(conn)
        if "fundamentals" in tables:
            result["fundamentals"] = {
                "rows": scalar(conn, "SELECT COUNT(*) FROM fundamentals"),
                "updated_at_min": str(scalar(conn, "SELECT MIN(updated_at) FROM fundamentals")),
                "updated_at_max": str(scalar(conn, "SELECT MAX(updated_at) FROM fundamentals")),
            }
        if "macro" in tables:
            result["macro"] = {
                "rows": scalar(conn, "SELECT COUNT(*) FROM macro"),
                "date_min": str(scalar(conn, "SELECT MIN(date) FROM macro")),
                "date_max": str(scalar(conn, "SELECT MAX(date) FROM macro")),
            }
    finally:
        conn.close()

    write_outputs(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def audit_prices(conn):
    out = {}
    out["rows"] = scalar(conn, "SELECT COUNT(*) FROM prices")
    out["tickers"] = scalar(conn, "SELECT COUNT(DISTINCT code) FROM prices")
    out["date_min"] = str(scalar(conn, "SELECT MIN(date) FROM prices"))
    out["date_max"] = str(scalar(conn, "SELECT MAX(date) FROM prices"))
    out["distinct_dates"] = scalar(conn, "SELECT COUNT(DISTINCT date) FROM prices")

    # Per-ticker history length and freshness.
    out["tickers_lt_100_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM (SELECT code FROM prices GROUP BY code HAVING COUNT(*) < 100)
    """)
    out["tickers_lt_150_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM (SELECT code FROM prices GROUP BY code HAVING COUNT(*) < 150)
    """)
    out["tickers_le_5_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM (SELECT code FROM prices GROUP BY code HAVING COUNT(*) <= 5)
    """)
    out["tickers_le_10_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM (SELECT code FROM prices GROUP BY code HAVING COUNT(*) <= 10)
    """)
    out["tickers_span_lt_500_days"] = scalar(conn, """
        SELECT COUNT(*) FROM (
            SELECT code FROM prices GROUP BY code
            HAVING MAX(date) - MIN(date) < 500
        )
    """)
    # Stale tickers: last bar well before the newest bar in the DB.
    for days in (5, 30, 90):
        out[f"tickers_last_bar_over_{days}d_before_max"] = scalar(conn, f"""
            SELECT COUNT(*) FROM (
                SELECT code, MAX(date) AS last_date FROM prices GROUP BY code
            ) WHERE last_date < (SELECT MAX(date) FROM prices) - {days}
        """)

    # Rows-per-ticker distribution (light summary).
    dist = conn.execute("""
        SELECT
            MIN(cnt), approx_quantile(cnt, 0.25), approx_quantile(cnt, 0.5),
            approx_quantile(cnt, 0.75), MAX(cnt)
        FROM (SELECT COUNT(*) AS cnt FROM prices GROUP BY code)
    """).fetchone()
    out["rows_per_ticker_min_q1_median_q3_max"] = list(dist)

    # Missing bars: compare each ticker's bar count with the number of
    # distinct DB dates inside its own first..last range. This is an
    # approximation (the DB date set is not an exchange calendar and
    # listing/delisting/halts are not distinguished).
    out["missing_bars_approx_total"] = scalar(conn, """
        WITH cal AS (SELECT DISTINCT date FROM prices),
        span AS (
            SELECT code, MIN(date) AS d0, MAX(date) AS d1, COUNT(*) AS cnt
            FROM prices GROUP BY code
        )
        SELECT COALESCE(SUM(expected - cnt), 0) FROM (
            SELECT s.cnt,
                   (SELECT COUNT(*) FROM cal c WHERE c.date BETWEEN s.d0 AND s.d1) AS expected
            FROM span s
        )
    """)
    out["tickers_with_missing_bars_approx"] = scalar(conn, """
        WITH cal AS (SELECT DISTINCT date FROM prices),
        span AS (
            SELECT code, MIN(date) AS d0, MAX(date) AS d1, COUNT(*) AS cnt
            FROM prices GROUP BY code
        )
        SELECT COUNT(*) FROM (
            SELECT s.cnt,
                   (SELECT COUNT(*) FROM cal c WHERE c.date BETWEEN s.d0 AND s.d1) AS expected
            FROM span s
        ) WHERE expected > cnt
    """)

    # OHLC integrity.
    out["ohlc_null_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM prices
        WHERE open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL OR volume IS NULL
    """)
    out["nonpositive_price_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM prices
        WHERE open <= 0 OR high <= 0 OR low <= 0 OR close <= 0
    """)
    out["high_below_open_close_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM prices WHERE high < GREATEST(open, close)
    """)
    out["low_above_open_close_rows"] = scalar(conn, """
        SELECT COUNT(*) FROM prices WHERE low > LEAST(open, close)
    """)
    out["negative_volume_rows"] = scalar(conn, "SELECT COUNT(*) FROM prices WHERE volume < 0")
    out["zero_volume_rows"] = scalar(conn, "SELECT COUNT(*) FROM prices WHERE volume = 0")

    # Large close-to-close jumps. These mix genuine earnings gaps with
    # possible split/dividend adjustment discontinuities; they are
    # "suspect" counts, not confirmed errors.
    for pct in (30, 50):
        out[f"close_jump_abs_over_{pct}pct_rows"] = scalar(conn, f"""
            SELECT COUNT(*) FROM (
                SELECT close / LAG(close) OVER (PARTITION BY code ORDER BY date) - 1 AS r
                FROM prices
            ) WHERE ABS(r) > {pct / 100.0}
        """)
    examples = conn.execute("""
        SELECT code, date, prev_close, close, r FROM (
            SELECT code, date, close,
                   LAG(close) OVER (PARTITION BY code ORDER BY date) AS prev_close,
                   close / LAG(close) OVER (PARTITION BY code ORDER BY date) - 1 AS r
            FROM prices
        ) WHERE ABS(r) > 0.5
        ORDER BY ABS(r) DESC LIMIT 20
    """).fetchall()
    out["close_jump_over_50pct_examples"] = [
        {"code": c, "date": str(d), "prev_close": pc, "close": cl, "return": r}
        for c, d, pc, cl, r in examples
    ]
    return out


def write_outputs(out_dir, result):
    with open(os.path.join(out_dir, "us_db_audit.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    lines = ["# US DB audit (read-only)", ""]
    lines.append(f"- generated_at_utc: {result['generated_at_utc']}")
    for name, meta in result["files"].items():
        lines.append(f"- {name}: {meta}")
    if "error" in result:
        lines.append(f"- error: {result['error']}")
    if "tables" in result:
        lines.append(f"- tables: {result['tables']}")
        lines.append(f"- table_rows: {result['table_rows']}")
    prices = result.get("prices")
    if prices:
        lines.append("")
        lines.append("## prices")
        for key, value in prices.items():
            if key == "close_jump_over_50pct_examples":
                lines.append(f"- {key}: {len(value)} shown in JSON")
            else:
                lines.append(f"- {key}: {value}")
    with open(os.path.join(out_dir, "us_db_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
