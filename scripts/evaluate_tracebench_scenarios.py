"""Run protocol-v2 scenario-aware TraceBench evaluation and write a JSON report."""

import argparse
import json
from pathlib import Path

from predictive_observability.tracebench_evaluation import (
    aggregate_seed_reports,
    run_bounded_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/tracebench-subset/tracebench"),
        help="Scenario directory; defaults to the committed derived subset.",
    )
    parser.add_argument(
        "--event-keys",
        type=Path,
        default=Path("data/tracebench-subset/preprocessed/eventId.json"),
    )
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--scenarios", type=int, default=4)
    parser.add_argument("--normal-scenarios", type=int, default=4)
    parser.add_argument("--max-tasks", type=int, default=30)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/reports/tracebench-scenario-evaluation.json"),
    )
    args = parser.parse_args()
    if args.seeds < 1:
        raise ValueError("--seeds must be positive")
    reports = [
        run_bounded_evaluation(
            args.data_dir,
            args.event_keys,
            seed=args.seed + index,
            max_scenarios=args.scenarios,
            max_normal_scenarios=args.normal_scenarios,
            max_tasks_per_scenario=args.max_tasks,
        )
        for index in range(args.seeds)
    ]
    report = {"seeds": aggregate_seed_reports(reports), "runs": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
