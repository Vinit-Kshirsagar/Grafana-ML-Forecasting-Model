"""Build a compact, deterministic TraceBench subset for a clean clone.

Source CSVs are read-only. Selection comes from the five published protocol-v2
runs. The compact run uses four failure families and four normal scenarios per
seed, capped at 30 tasks per collection.
"""

import argparse
import hashlib
import json
from pathlib import Path

from predictive_observability.tracebench_evaluation import collect_tracebench

SEEDS = list(range(20261221, 20261226))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/tracebench"))
    parser.add_argument("--preprocessed", type=Path, default=Path("data/preprocessed"))
    parser.add_argument(
        "--report", type=Path, default=Path("docs/reports/tracebench-protocol-v2.json")
    )
    parser.add_argument("--output", type=Path, default=Path("data/tracebench-subset"))
    parser.add_argument("--max-tasks", type=int, default=30)
    parser.add_argument("--scenarios", type=int, default=4)
    parser.add_argument("--normal-scenarios", type=int, default=4)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    selections: dict[str, set[str]] = {}
    # Failure groups are selected and capped by the same collector as the report.
    # max_normal_scenarios avoids rereading every normal collection on disk.
    for run in report["runs"]:
        groups, _metadata = collect_tracebench(
            args.source,
            args.preprocessed / "eventId.json",
            seed=run["random_seed"],
            max_scenarios=args.scenarios,
            max_normal_scenarios=args.normal_scenarios,
            max_tasks_per_scenario=args.max_tasks,
        )
        for group in groups:
            selections[group["scenario"]] = set(group["task_ids"])
    # The compact run is deterministic, not a claim to reproduce full metrics.
    for scenario in selections.copy():
        source = args.source / scenario / "event.csv"
        if not source.exists():
            raise FileNotFoundError(source)

    args.output.mkdir(parents=True, exist_ok=True)
    preprocessed = args.output / "preprocessed"
    preprocessed.mkdir(exist_ok=True)
    records = []
    for scenario, keep in sorted(selections.items()):
        source = args.source / scenario / "event.csv"
        target_dir = args.output / "tracebench" / scenario
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "event.csv"
        with (
            source.open(encoding="utf-8", newline="") as src,
            target.open("w", encoding="utf-8", newline="") as dst,
        ):
            dst.write(src.readline())
            for line in src:
                if line.split(",", 1)[0] in keep:
                    dst.write(line)
        records.append(
            {
                "scenario": scenario,
                "source_path": str(source),
                "source_sha256": sha256(source),
                "subset_path": str(target.relative_to(args.output)),
                "subset_sha256": sha256(target),
                "label": "failure" if scenario.startswith(("AN_", "COM_")) else "normal",
            }
        )
    for name in ("eventId.json", "normal_taskId.json", "failure_taskId.json"):
        (preprocessed / name).write_bytes((args.preprocessed / name).read_bytes())
    manifest = {
        "format_version": 1,
        "protocol": "tracebench-protocol-v2-compact",
        "seeds": SEEDS,
        "max_tasks_per_scenario": args.max_tasks,
        "scenario_count": len(records),
        "source_directory": str(args.source),
        "source_report": str(args.report),
        "event_dictionary_sha256": sha256(args.preprocessed / "eventId.json"),
        "normal_task_ids_sha256": sha256(args.preprocessed / "normal_taskId.json"),
        "failure_task_ids_sha256": sha256(args.preprocessed / "failure_taskId.json"),
        "scenarios": records,
        "note": (
            "Derived from read-only TraceBench scenario CSVs; "
            "labels remain collection names."
        ),
        "command": (
            "python scripts/evaluate_tracebench_scenarios.py "
            f"--scenarios {args.scenarios} --normal-scenarios {args.normal_scenarios} "
            f"--max-tasks {args.max_tasks} --seeds 5"
        ),
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "scenario_count": len(records)}, indent=2))


if __name__ == "__main__":
    main()
