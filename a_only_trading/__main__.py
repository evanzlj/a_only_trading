from __future__ import annotations

import argparse
import json

from .config import load_config
from .runner import replay


def main() -> None:
    parser = argparse.ArgumentParser(prog="a-only-trading")
    sub = parser.add_subparsers(dest="cmd", required=True)

    replay_parser = sub.add_parser("replay", help="Replay paper strategies over available data.")
    replay_parser.add_argument("--config", default="config/default.json")
    replay_parser.add_argument("--feature-cache", default=None, help="Optional research features.parquet for parity checks.")

    run_once_parser = sub.add_parser("run-once", help="Single paper cycle. Currently replays latest local data snapshot.")
    run_once_parser.add_argument("--config", default="config/default.json")
    run_once_parser.add_argument("--feature-cache", default=None)

    args = parser.parse_args()
    config = load_config(args.config)

    if args.cmd in {"replay", "run-once"}:
        summary = replay(config, feature_cache=args.feature_cache)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
