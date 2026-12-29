"""Compute normalized errors from a specified repository without changing its inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

if __package__:
    from .csv_input import read_numeric_csv, unique_index
else:
    from csv_input import read_numeric_csv, unique_index


def normalized_errors(repo: Path) -> pd.DataFrame:
    """Maximize the value over admissible W=24 words by finite-state DP."""
    sys.path.insert(0, str(repo / "src"))
    from redundancy_exp import make_default_systems
    from redundancy_exp.corruption import system_base_float

    sources = {}
    for exp in (3, 4):
        path = repo / f"results/data/experiment_{exp:02}/summary.csv"
        df = read_numeric_csv(path)
        sources[exp] = unique_index(df[df.W == 24], "system", str(path))

    rows = []
    for name, system in make_default_systems().items():
        beta = system_base_float(system)
        cap = 24 if name == "binary" else 1 if name == "signed2_naf" else system.degree - 1
        alphabet = (-1, 0, 1) if name == "signed2_naf" else (0, 1)
        states = {0: 0.0}
        for i in range(12, -12, -1):
            nxt = {}
            for run, val in states.items():
                for digit in alphabet:
                    if digit and run == cap:
                        continue
                    length = run + 1 if digit else 0
                    nxt[length] = max(nxt.get(length, float("-inf")), val + digit * beta**i)
            states = nxt
        vmax = max(states.values())
        for exp, source in sources.items():
            r = source.loc[name]
            rows.append(
                dict(
                    experiment=exp,
                    system=name,
                    W=24,
                    Vmax=vmax,
                    NMAE=r.mean_abs_error / vmax,
                    NDelta_max=r.worst_abs_error / vmax,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional destination CSV")
    args = parser.parse_args()
    frame = normalized_errors(args.repo.resolve())
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        frame.to_csv(args.output, index=False, lineterminator="\n")
    print(frame.to_string(index=False))
