# Deployment Notes

The first server version can run as a cron job after the market-data sync finishes.

```bash
cd /path/to/a_only_trading
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python3 -m a_only_trading run-once --config config/default.json
```

Expected input layout:

```text
data/exports/
  ohlcv/btcusdt_15m.csv
  ohlcv/btcusdt_4h.csv
  ohlcv/solusdt_15m.csv
  ohlcv/solusdt_4h.csv
  taker_flow/btcusdt_15m.csv
  taker_flow/solusdt_15m.csv
```

Default config currently points to `../research_lab/data/exports` for local development.
On the Singapore server, change `data_dir` in `config/default.json` to the local synced export directory.

Outputs:

```text
state/paper_events.jsonl
state/paper_orders.jsonl
state/paper_trades.jsonl
state/latest_state.json
```

Current strategy policy:

- `BTC_highvol_edge030_Q1Q2` is the main paper strategy.
- `BTC_combined_edge030_Q1Q2` is observation-only.
- `SOL_short_edge030_Q1Q2` is the SOL short-only paper expansion strategy.
- No live exchange orders are sent by this project yet.
