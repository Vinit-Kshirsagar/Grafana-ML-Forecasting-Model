"""Run the chronological BGL window evaluation and write a JSON report."""

import argparse
import json
from pathlib import Path

from predictive_observability.bgl_evaluation import prepare_bgl, run_bgl_evaluation
from predictive_observability.tracebench_evaluation import aggregate_seed_reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bgl/BGL.log"))
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--max-lines", type=int, default=1_000_000, help="0 reads the full file")
    parser.add_argument("--snapshot", type=Path, default=Path("state/bgl-drain3.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/reports/bgl-evaluation.json"))
    args = parser.parse_args()
    if args.seeds < 1:
        raise ValueError("--seeds must be positive")
    prepared = prepare_bgl(
        args.data,
        window_size=args.window_size,
        max_lines=args.max_lines,
        snapshot_path=args.snapshot,
    )
    reports = [
        run_bgl_evaluation(
            args.data,
            seed=args.seed + index,
            window_size=args.window_size,
            max_lines=args.max_lines,
            snapshot_path=args.snapshot,
            prepared=prepared,
        )
        for index in range(args.seeds)
    ]
    report = {"seeds": aggregate_seed_reports(reports), "runs": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
