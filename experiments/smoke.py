"""Run all seven CLIs on small inputs and verify fresh results without requiring TeX."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/smoke"
SMALL = ["--widths", "8", "--trials", "100"]
JOBS = [
    ("clean_representation", SMALL, 5, []),
    ("arithmetic_canonicalization", SMALL, 5, ["cascade_histogram"]),
    ("single_digit_corruption", SMALL, 5, ["position_summary"]),
    (
        "local_burst_corruption",
        SMALL + ["--burst-widths", "2", "3", "4", "5"],
        5,
        ["burst_width_summary"],
    ),
    (
        "exhaustive",
        ["--widths", "4", "--burst-widths", "2", "3", "4"],
        5,
        ["single_digit_summary", "burst_by_width"],
    ),
    ("algebraic_burst", SMALL, 3, []),
    ("guard_digits", SMALL + ["--guards", "0", "2"], 10, []),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for i, (slug, options, size, details) in enumerate(JOBS, start=1):
            name = f"experiment_{i:02}"
            script = ROOT / "experiments" / f"{name}_{slug}.py"
            dest = Path(tmp) / name
            subprocess.run(
                [sys.executable, str(script), *options, "--output-dir", str(dest)],
                cwd=ROOT,
                check=True,
            )
            for table in ["summary", *details]:
                path = dest / f"{table}.csv"
                with path.open(newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if not rows or (table == "summary" and len(rows) != size):
                    raise ValueError(f"{path}: unexpected row count {len(rows)}")
                if i == 6 and any(int(r["injections_made"]) <= 0 for r in rows):
                    raise ValueError("The smoke sample must exercise every targeted substitution")
        for path in Path(tmp).glob("experiment_*/*"):
            target = OUT / path.parent.name / path.name
            target.parent.mkdir(exist_ok=True)
            path.replace(target)
    print("All seven experiment scripts passed smoke checks in results/smoke/.")


if __name__ == "__main__":
    main()
