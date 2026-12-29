"""Verify archived data and recompute derived checks in memory, including under python -O."""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__:
    from .csv_input import read_numeric_csv, unique_index
    from .normalized_errors import normalized_errors
else:
    from csv_input import read_numeric_csv, unique_index
    from normalized_errors import normalized_errors

SYSTEMS = ("binary", "signed2_naf", "phi", "tribonacci", "tetranacci")
MULTI = SYSTEMS[2:]
WIDTHS = (8, 12, 16, 20, 24)
GUARDS = (0, 2, 4, 8, 12, 16)
DATA = {f"experiment_{n:02}/summary.csv" for n in range(1, 8)} | {
    "experiment_02/cascade_histogram.csv",
    "experiment_03/position_summary.csv",
    "experiment_04/burst_width_summary.csv",
    "experiment_05/single_digit_summary.csv",
    "experiment_05/burst_by_width.csv",
}
AUDITS = {
    "burst_mechanisms.csv",
    "guard_audit.csv",
    "normalized_errors.csv",
    "signed_naf_exact_counts.csv",
    "tail_scales.csv",
    "targeted_audit.csv",
    "validation_summary.json",
}
INPUTS = {f"results/data/{x}" for x in DATA} | {f"results/audit/{x}" for x in AUDITS}
JOURNAL_INPUTS = {
    x
    for x in INPUTS
    if not any(
        k in x
        for k in (
            "experiment_05/",
            "experiment_06/",
            "targeted_audit.csv",
            "signed_naf_exact_counts.csv",
            "validation_summary.json",
        )
    )
}


def require(condition, message):
    if not np.all(condition):
        if isinstance(condition, pd.Series):
            bad_keys = condition.index[~condition].tolist()[:3]
            message += f" at {bad_keys}"
        raise ValueError(message)


def verify_inputs(repo, journal_only=False):
    """Check the complete inventory, then every file needed for this export."""
    expected = json.loads((repo / "results/input_sha256.json").read_text(encoding="utf-8"))
    require(set(expected) == INPUTS, f"Unexpected checksum inventory: {set(expected) ^ INPUTS}")
    checked = {}
    for name in sorted(JOURNAL_INPUTS if journal_only else INPUTS):
        path = repo / name
        require(path.is_file(), f"Missing archived input: {name}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(
            actual == expected[name], f"Archived input changed: {name}. Restore the released file."
        )
        checked[name] = actual
    return checked


def indexed(frame, keys, levels, label):
    """Align by key and reject missing, duplicate, unexpected or nonfinite rows."""
    require(not frame.isna().any().any(), f"{label}: missing values")
    require(
        np.isfinite(frame.select_dtypes(include="number").to_numpy()), f"{label}: nonfinite value"
    )
    frame = unique_index(frame, keys, label)
    expected = set(product(*levels)) if len(keys) > 1 else set(levels[0])
    require(set(frame.index) == expected, f"{label}: unexpected keys {set(frame.index) ^ expected}")
    return frame.sort_index()


def compare(left, right, label, *, exact=False):
    if isinstance(left, pd.Series) and isinstance(right, pd.Series):
        require(left.index.equals(right.index), f"{label}: mismatched keys")
    ok = np.equal(left, right) if exact else np.isclose(left, right, rtol=0, atol=1e-12)
    if not np.all(ok):
        bad = left.index[~np.asarray(ok)].tolist()[:3] if isinstance(left, pd.Series) else ""
        raise ValueError(f"{label}: value mismatch {bad}")


def check_counts(frame, columns, label):
    for col in columns:
        values = frame[col]
        require(
            (values >= 0) & (values <= frame.trials) & (values % 1 == 0),
            f"{label}: invalid count in {col}",
        )


def verify_targeted(t, e):
    """An eligible sampled word receives exactly one of its possible injections."""
    check_counts(
        t, ["injections", "interior", "boundary", "overflow", "truncation"], "targeted_audit.csv"
    )
    length = t.index.get_level_values("system").map({"phi": 3, "tribonacci": 4, "tetranacci": 5})
    slots = t.index.get_level_values("W") - length + 1
    require(
        (t.placements >= t.injections)
        & (t.placements % 1 == 0)
        & (t.injections > 0)
        & (t.placements <= t.injections * slots),
        "targeted_audit.csv: placements outside the possible range for these injections",
    )
    compare(t.trials, e.trials, "targeted_audit.csv trials", exact=True)
    compare(t.injections, e.injections_made, "targeted_audit.csv injections", exact=True)
    compare(t.interior + t.boundary, t.injections, "targeted_audit.csv split", exact=True)
    for col in (
        "detected",
        "admissible",
        "exact_structural",
        "exact_semantic",
        "same_word",
        "success",
    ):
        compare(t[col], t.injections, f"targeted_audit.csv {col}", exact=True)
    for col in ("overflow", "truncation", "max_error"):
        compare(t[col], 0, f"targeted_audit.csv {col}", exact=True)
    compare(t.max_steps, 1, "targeted_audit.csv max steps", exact=True)
    compare(
        t.detected / t.injections, e.structural_detectability_rate, "targeted_audit.csv detection"
    )
    compare(
        t.exact_semantic / t.injections, e.semantic_survival_rate, "targeted_audit.csv survival"
    )


def verify_guards(g, e):
    mapping = {
        "tolerance_exact": "arithmetic_exactness_rate",
        "success": "canonicalization_success_rate",
        "overflow": "overflow_rate",
        "truncation": "truncation_rate",
    }
    check_counts(
        g,
        [
            *mapping,
            "exact_post_projection",
            "exact_extended",
            "no_overflow_trials",
            "tolerance_false_positive",
            "tolerance_false_negative",
        ],
        "guard_audit.csv",
    )
    compare(g.trials, e.trials, "guard_audit.csv trials", exact=True)
    compare(
        g.no_overflow_trials,
        g.trials - g.overflow,
        "guard_audit.csv no_overflow_trials",
        exact=True,
    )
    for col, rate in mapping.items():
        compare(g[col], np.rint(e[rate] * e.trials), f"guard_audit.csv {col}", exact=True)
    for col in (
        "mean_abs_error",
        "worst_abs_error",
        "mean_normalization_steps",
        "max_normalization_steps",
        "p99_normalization_steps",
    ):
        compare(g[col], e[col], f"guard_audit.csv {col}")
    for col in ("tolerance_false_positive", "tolerance_false_negative"):
        compare(g[col], 0, f"guard_audit.csv {col}", exact=True)
    compare(
        g.tolerance_exact, g.exact_post_projection, "guard_audit.csv projected equality", exact=True
    )


def validate(repo, *, journal_only=False):
    repo = Path(repo).resolve()
    verified = verify_inputs(repo, journal_only)
    sys.path.insert(0, str(repo / "src"))
    from redundancy_exp import make_default_systems
    from redundancy_exp.corruption import system_base_float

    def audit(name):
        return read_numeric_csv(repo / "results/audit" / f"{name}.csv")

    def experiment(n):
        return read_numeric_csv(repo / f"results/data/experiment_{n:02}/summary.csv")

    def sweep(frame, label, names=SYSTEMS):
        return indexed(frame, ["system", "W"], [names, WIDTHS], label)

    checks = {}
    if not journal_only:
        widths = range(4, 17, 2)
        d = indexed(audit("signed_naf_exact_counts"), ["W"], [widths], "NAF")
        e = experiment(5)
        e = indexed(e[e.system == "signed2_naf"], ["W"], [widths], "E5 NAF")
        compare(d.codebook, e.total_words, "NAF codebook", exact=True)
        for prefix in ("single", "burst"):
            compare(
                d[f"{prefix}_total"],
                e[f"{prefix}_total_corruptions"],
                f"NAF {prefix} totals",
                exact=True,
            )
            compare(
                d[f"{prefix}_admissible"],
                e[f"{prefix}_structural_exactness_count"],
                f"NAF {prefix} admissible",
                exact=True,
            )
            compare(e[f"{prefix}_semantic_survival_count"], 0, f"NAF {prefix} survival", exact=True)
            compare(
                d[f"{prefix}_exact_rate"],
                e[f"{prefix}_structural_exactness_rate"],
                f"NAF {prefix} rate",
            )
        checks["signed_naf_all_seven_widths_integer_counts"] = True

    b = sweep(audit("burst_mechanisms"), "burst")
    e = sweep(experiment(4), "E4")
    check_counts(
        b,
        [
            "semantic",
            "structural_exact",
            "semantic_and_exact",
            "semantic_without_exact",
            "semantic_with_boundary_flag",
        ],
        "burst_mechanisms.csv",
    )
    compare(b.trials, e.trials, "burst_mechanisms.csv trials", exact=True)
    for col, rate in (
        ("semantic", "semantic_survival_rate"),
        ("structural_exact", "structural_exactness_rate"),
    ):
        compare(b[col], np.rint(e[rate] * e.trials), f"burst_mechanisms.csv {col}", exact=True)
    compare(
        b.semantic,
        b.semantic_and_exact + b.semantic_without_exact,
        "burst_mechanisms.csv split",
        exact=True,
    )
    compare(
        b.semantic_without_exact,
        b.semantic_with_boundary_flag,
        "burst_mechanisms.csv boundary",
        exact=True,
    )
    compare(e.truncation_rate, 0, "burst_mechanisms.csv truncation", exact=True)
    checks["burst_decomposition_all_25_configurations"] = True

    if not journal_only:
        verify_targeted(
            sweep(audit("targeted_audit"), "targeted", MULTI), sweep(experiment(6), "E6", MULTI)
        )
        checks["targeted_all_15_configurations_exact_word_recovery"] = True

    keys = ["system", "W", "guard_digits"]
    g = indexed(audit("guard_audit"), keys, [SYSTEMS, [16], GUARDS], "guard_audit.csv")
    e = experiment(7)
    verify_guards(g, indexed(e[e.W == 16], keys, [SYSTEMS, [16], GUARDS], "E7"))
    checks.update(
        guard_all_30_W16_configurations=True,
        guard_tolerance_false_positive=0,
        guard_tolerance_false_negative=0,
    )

    tails = []
    for name, system in make_default_systems().items():
        if name in MULTI:
            beta = system_base_float(system)
            for guard in (0, 16):
                r = g.loc[(name, 16, guard)]
                if guard == 16:
                    require(
                        r.exact_extended == r.no_overflow_trials, f"{name}: unsupported exact zero"
                    )
                scale = 2 * beta ** (-(7 + guard + 1)) / (1 - 1 / beta)
                tails.append(
                    dict(
                        system=name,
                        guard_digits=guard,
                        tail_scale=scale,
                        ratio=r.max_extended_error_no_overflow / scale,
                    )
                )

    derived = {"normalized_errors": normalized_errors(repo), "tail_scales": pd.DataFrame(tails)}
    for name, index, levels in (
        ("normalized_errors", ["experiment", "system", "W"], [[3, 4], SYSTEMS, [24]]),
        ("tail_scales", ["system", "guard_digits"], [MULTI, [0, 16]]),
    ):
        saved = indexed(audit(name), index, levels, name)
        calculated = indexed(derived[name], index, levels, name)
        for col in calculated:
            compare(saved[col], calculated[col], f"{name} {col}")
    if not journal_only:
        summary = json.loads(
            (repo / "results/audit/validation_summary.json").read_text(encoding="utf-8")
        )
        require(summary == checks, "validation_summary.json disagrees with computed checks")
    return verified, checks, derived


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, help="Optional output directory for recomputed tables and summary"
    )
    args = parser.parse_args()
    try:
        inputs, checks, derived = validate(args.repo)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    report = json.dumps(checks, indent=2)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, frame in derived.items():
            frame.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
        (args.out / "validation_summary.json").write_text(
            report + "\n", encoding="utf-8", newline="\n"
        )
    print(f"Verified {len(inputs)} archived files")
    print(report)
