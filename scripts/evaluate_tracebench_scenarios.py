"""Run bounded, scenario-aware TraceBench evaluation and write a JSON report."""

import argparse
import json
from pathlib import Path

from predictive_observability.tracebench_evaluation import run_bounded_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/tracebench"))
    parser.add_argument("--event-keys", type=Path, default=Path("data/preprocessed/eventId.json"))
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument(
        "--scenarios",
        type=int,
        default=6,
        help="Failure families to sample before two are held out",
    )
    parser.add_argument("--normal-scenarios", type=int, default=6)
    parser.add_argument(
        "--max-tasks", type=int, default=100, help="Maximum sampled tasks per scenario"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/tracebench-scenario-evaluation.json")
    )
    parser.add_argument(
        "--failure-family",
        action="append",
        dest="families",
        help="Optional family to include, for example AN_Data_corruptBlk; repeat to include more",
    )
    args = parser.parse_args()
    report = run_bounded_evaluation(
        args.data_dir,
        args.event_keys,
        seed=args.seed,
        max_scenarios=args.scenarios,
        max_normal_scenarios=args.normal_scenarios,
        max_tasks_per_scenario=args.max_tasks,
        failure_families=set(args.families) if args.families else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
