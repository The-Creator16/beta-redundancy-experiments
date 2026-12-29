"""Regression cases for numerical plots, immutable inputs and runner boundaries."""

from __future__ import annotations

import csv
import hashlib
import json
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from audit.validate_audits import validate, verify_inputs
from build_release import checked_join, export_table, table_data
from experiment_05_exhaustive import run_exhaustive_for_system
from experiment_06_algebraic_burst import run_algebraic_burst
from experiment_07_guard_digits import run_guard_digit_trial
from plot_metrics import PHI_NONZERO_DENSITY, compute_tail_distribution
from redundancy_exp import DigitWindow, make_default_systems


def test_uniform_density_limit_from_exact_counts():
    # C_n counts legal words. U_n counts all the ones in those words.
    counts, ones = [1, 2], [0, 1]
    for width in range(2, 1001):
        ones.append(ones[-1] + ones[-2] + counts[-2])
        counts.append(counts[-1] + counts[-2])
    for n in range(1, 9):
        words = ["".join(w) for w in product("01", repeat=n) if "11" not in "".join(w)]
        assert (len(words), sum(w.count("1") for w in words)) == (counts[n], ones[n])
    assert (counts[24], ones[24]) == (121393, 823800)
    assert ones[1000] / (1000 * counts[1000]) == pytest.approx(PHI_NONZERO_DENSITY, abs=0.00016)


def test_tail_includes_missing_thresholds():
    df = pd.read_csv(ROOT / "results/data/experiment_02/cascade_histogram.csv")
    steps, tail = compute_tail_distribution(df.query("system == 'tetranacci' and W == 24"))
    np.testing.assert_array_equal(steps, np.arange(70))
    np.testing.assert_allclose(tail[62:68], [0.0005] + [0.0004] * 5)
    assert tail[0] == pytest.approx(1.0)
    assert np.all(np.diff(tail) <= 0)


@pytest.fixture
def copy_inputs(tmp_path):
    base = tmp_path / "copy"
    for folder in ("results/data", "results/audit", "src"):
        shutil.copytree(ROOT / folder, base / folder)
    shutil.copyfile(ROOT / "results/input_sha256.json", base / "results/input_sha256.json")
    return base


def change_cell(base, filename, column, value, *, update_pin=False):
    path = base / "results/audit" / filename
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0][column] = value
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if update_pin:
        index = base / "results/input_sha256.json"
        mapping = json.loads(index.read_text())
        mapping[path.relative_to(base).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        index.write_text(json.dumps(mapping))


def test_audits_are_read_only(copy_inputs):
    before = verify_inputs(copy_inputs)
    assert len(before) == 19
    assert validate(copy_inputs)[0] == before
    assert verify_inputs(copy_inputs) == before


def test_optimized_python_rejects_bad_targeted_counts_even_after_repin(copy_inputs):
    change_cell(copy_inputs, "targeted_audit.csv", "placements", 1, update_pin=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(ROOT / "experiments/audit/validate_audits.py"),
            "--repo",
            str(copy_inputs),
        ],
        text=True,
        capture_output=True,
    )
    assert proc.returncode != 0
    assert "placements" in proc.stderr


@pytest.mark.parametrize(
    "filename,column,value,match",
    [
        ("guard_audit.csv", "no_overflow_trials", 1, "no_overflow_trials"),
        ("targeted_audit.csv", "same_word", 0, "same_word"),
        ("burst_mechanisms.csv", "W", 12, "duplicate"),
        ("tail_scales.csv", "ratio", 2, "ratio"),
        ("normalized_errors.csv", "Vmax", 1, "Vmax"),
    ],
)
def test_bad_value_or_duplicate_key(copy_inputs, filename, column, value, match):
    change_cell(copy_inputs, filename, column, value, update_pin=True)
    with pytest.raises(ValueError, match=match):
        validate(copy_inputs)


def test_supplementary_export_rejects_corruption_before_rendering(copy_inputs, monkeypatch):
    import build_release

    change_cell(copy_inputs, "targeted_audit.csv", "placements", 1)
    monkeypatch.setattr(build_release, "ROOT", copy_inputs)
    with pytest.raises(ValueError, match="Archived input changed.*targeted"):
        build_release.build("supplementary")
    assert not (copy_inputs / "results/supplementary").exists()


def test_input_manifest_cannot_drop_a_file(copy_inputs):
    p = copy_inputs / "results/input_sha256.json"
    files = json.loads(p.read_text())
    files.pop("results/audit/targeted_audit.csv")
    p.write_text(json.dumps(files))
    with pytest.raises(ValueError, match="inventory"):
        verify_inputs(copy_inputs)


def test_journal_has_no_dependency_on_s7(copy_inputs):
    (copy_inputs / "results/audit/targeted_audit.csv").unlink()
    validate(copy_inputs, journal_only=True)
    j, s = table_data(copy_inputs / "results/data", copy_inputs / "results/audit", "journal")
    assert len(j) == 5 and not s


def test_join_rejects_missing_keys():
    with pytest.raises(ValueError, match="Unmatched"):
        checked_join(pd.DataFrame({"W": [8, 12]}), pd.DataFrame({"W": [8]}), ["W"])


def test_exhaustive_omits_impossible_bursts():
    s = make_default_systems()["binary"]
    w = DigitWindow.balanced(4)
    summary, rows = run_exhaustive_for_system(s, w, [2, 5], include_bursts=True)
    assert summary["burst_widths"] == "2"
    assert summary["burst_total_corruptions"] == 144
    assert len(rows) == 1 and rows[0]["burst_total_corruptions"] == 144
    for invalid in ([2, 2], [5], [0]):
        with pytest.raises(ValueError):
            run_exhaustive_for_system(s, w, invalid, include_bursts=True)


def test_no_eligible_word_has_no_conditional_rate():
    out = run_algebraic_burst(
        make_default_systems()["phi"], DigitWindow.balanced(2), 10, np.random.default_rng(42)
    )
    assert out["injections_made"] == 0
    assert out["structural_detectability_rate"] is None
    assert out["semantic_survival_rate"] is None
    assert out["mean_abs_error"] is None


@pytest.mark.parametrize("guard,trials", [(-1, 5), (2, 0), (2, -5)])
def test_invalid_guard_inputs(guard, trials):
    with pytest.raises(ValueError):
        run_guard_digit_trial(
            make_default_systems()["binary"],
            DigitWindow.balanced(8),
            guard,
            trials,
            np.random.default_rng(100),
        )


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="requires a TeX installation")
def test_exported_tabular_widths(tmp_path):
    dest = tmp_path / "tables"
    dest.mkdir()
    tables = table_data(ROOT / "results/data", ROOT / "results/audit")
    for group, frames in zip(("journal", "supplementary"), tables, strict=True):
        for name, (frame, note) in frames.items():
            export_table(frame, tmp_path, group + "_" + name, note)
    fragments = sorted(dest.glob("*.tex"))
    assert len(fragments) == 14
    lines = [r"\documentclass[10pt,a4paper]{article}", r"\newsavebox{\sample}", r"\begin{document}"]
    for path in fragments:
        lines.extend(
            [
                r"\sbox{\sample}{\input{" + path.name + "}}",
                r"\ifdim\wd\sample>\linewidth\errmessage{Table too wide " + path.name + r"}\fi",
                r"\noindent\usebox{\sample}\par\clearpage",
            ]
        )
    lines.append(r"\end{document}")
    (dest / "probe.tex").write_text("\n".join(lines))
    proc = subprocess.run(
        ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "probe.tex"],
        cwd=dest,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and "Overfull" not in proc.stdout, proc.stdout[-1200:]


def test_terminal_words_and_distinct_ambient_values():
    # A pair (a, b) denotes a + b*phi. Multiplication by phi maps it to (b, a+b).
    def value(word):
        a, b = 0, 0
        for bit in word:
            a, b = b + int(bit), a + b
        return a, b

    current, following = 2, 3  # F_3 and F_4
    for width in range(13):
        words = ["".join(w) for w in product("01", repeat=width)]
        terminal = [word for word in words if "011" not in word]
        assert len(terminal) == len(set(map(value, words))) == current - 1
        assert set(map(value, terminal)) == set(map(value, words))
        current, following = following, current + following


@pytest.mark.parametrize(
    "runner,options,option_name",
    [
        ("05_exhaustive", ["--widths", "4", "--burst-widths", "2", "2"], "--burst-widths"),
        ("05_exhaustive", ["--widths", "4", "--burst-widths", "5"], "--no-bursts"),
        ("06_algebraic_burst", ["--trials", "0"], "--trials"),
        ("07_guard_digits", ["--guards", "-1"], "--guards"),
        ("07_guard_digits", ["--trials", "0"], "--trials"),
    ],
)
def test_bad_arguments_stop_before_writing(tmp_path, runner, options, option_name):
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / f"experiment_{runner}.py"),
            *options,
            "--output-dir",
            str(tmp_path),
        ],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 2 and option_name in proc.stderr
    assert not list(tmp_path.iterdir())


def test_empty_targeted_sample_replaces_stale_results(tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text("stale")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments/experiment_06_algebraic_burst.py"),
            "--widths",
            "2",
            "--trials",
            "10",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )
    rows = pd.read_csv(path)
    assert len(rows) == 3 and rows.injections_made.eq(0).all()
    assert (
        rows[["structural_detectability_rate", "semantic_survival_rate", "mean_abs_error"]]
        .isna()
        .all()
        .all()
    )


def test_audit_cli_respects_repository_and_separate_output(copy_inputs, tmp_path):
    dest = tmp_path / "derived"
    expected = verify_inputs(copy_inputs)
    subprocess.run(
        [
            sys.executable,
            "-O",
            str(ROOT / "experiments/audit/validate_audits.py"),
            "--repo",
            str(copy_inputs),
            "--out",
            str(dest),
        ],
        cwd=tmp_path,
        check=True,
    )
    assert {p.name for p in dest.iterdir()} == {
        "normalized_errors.csv",
        "tail_scales.csv",
        "validation_summary.json",
    }
    assert verify_inputs(copy_inputs) == expected


def test_supplementary_system_order_after_join():
    _, tables = table_data(ROOT / "results/data", ROOT / "results/audit")
    for number in range(2, 7):
        assert tables[f"table_S{number}"][0].system.tolist() == [
            "binary",
            "signed2_naf",
            "phi",
            "tribonacci",
            "tetranacci",
        ]


def test_table_five_preserves_decimal_precision(tmp_path):
    journal, _ = table_data(ROOT / "results/data", ROOT / "results/audit")
    frame, note = journal["table_5"]
    (tmp_path / "tables").mkdir()
    export_table(frame, tmp_path, "journal_table_5", note)
    with (tmp_path / "tables/journal_table_5.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["system"] == "phi" and row["guard_digits"] == "0"
    assert row["workspace_error"] == "0.03444185374864617"
