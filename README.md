# A-only Trading

Paper-trading service for the A-only structural mean-reversion playbook.

Current scope:

- Generate BTC/SOL A-only radar signals from 15m OHLCV + 4H structure + taker flow.
- Consume signals with the first-fish playbook:
  `A-only -> fakeout -> reclaim -> retest/hold -> next-bar-open entry -> mid_range`.
- Paper trade the strict candidate:
  `BTC_highvol_edge030_Q1Q2`.
- Paper trade the SOL expansion candidate:
  `SOL_short_edge030_Q1Q2`.
- Track the broader observation candidate:
  `BTC_combined_edge030_Q1Q2`.

This is intentionally not a live trading bot yet. It is the paper bridge between research and execution.

## Quick Start

From `/Users/evanzhang/Documents/repo/coin_strategy/a_only_trading`:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python3 -m a_only_trading replay --config config/default.json
```

By default, data is read from `../research_lab/data/exports` and results are written to:

- `state/paper_events.jsonl`
- `state/paper_orders.jsonl`
- `state/paper_trades.jsonl`
- `state/latest_state.json`

## Strategy Status

Main paper candidate:

- symbol: `BTC/USDT`
- regime gate: `high_vol`
- flow gate: `Q1Q2_reverse`
- setup window: `48` bars
- stop: `edge_0.30`
- target: `mid_range`

Observation candidate:

- same as above, but regime gate is `compression_or_high_vol`.

SOL expansion candidate:

- symbol: `SOL/USDT`
- radar profile: `conservative`
- side: short-only (`side=-1`, resistance-side MR)
- flow gate: `Q1Q2_reverse`
- regime gate: `all`
- stop: `edge_0.30`
- target: `mid_range`

Research source:

- `/Users/evanzhang/Documents/repo/coin_strategy/research_lab/results/btc_first_fish_strict_validation/report.md`
- `/Users/evanzhang/Documents/repo/coin_strategy/research_lab/results/aonly_symbol_profile_matrix/report.md`
