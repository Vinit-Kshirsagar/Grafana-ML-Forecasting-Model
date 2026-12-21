"""Run the ten-scenario correlation benchmark and weight sensitivity report."""

import argparse
import json
from pathlib import Path

from predictive_observability.config import load_config
from predictive_observability.scenario_benchmark import (
    run_scenario_benchmark,
    weight_sensitivity,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/services.yaml"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=Path("docs/reports/correlation-benchmark.json")
    )
    parser.add_argument(
        "--sensitivity-output",
        type=Path,
        default=Path("docs/reports/correlation-sensitivity.json"),
    )
    args = parser.parse_args()
    config = load_config(args.config)
    benchmark = run_scenario_benchmark(config, repeats=args.repeats)
    sensitivity = weight_sensitivity(config, repeats=args.repeats)
    for path, payload in (
        (args.output, benchmark),
        (args.sensitivity_output, sensitivity),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"benchmark": benchmark["aggregate"], "sensitivity": sensitivity}, indent=2))


if __name__ == "__main__":
    main()
