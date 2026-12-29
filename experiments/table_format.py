"""Publication formatting for the 14 exported tables. Numeric CSVs remain unrounded."""

from __future__ import annotations

import re

LABELS = {
    "binary": "Binary",
    "signed2_naf": "Signed NAF",
    "phi": "Phi",
    "tribonacci": "T3",
    "tetranacci": "T4",
}
TEX_LABELS = {"Phi": r"$\Phi$", "T3": "$T_3$", "T4": "$T_4$"}

# Compact headings let the widest tables fit a 345 pt article column.
HEADINGS = {
    "system": "System",
    "channel": "Channel",
    "W": "$W$",
    "L": "$L$",
    "R": "$R$",
    "codebook_size": r"$|\mathcal C|$",
    "ambient_size": "$|A|^W$",
    "codebook_sparsity": "$s$",
    "capacity_bits_per_digit": "$C_X$",
    "normalized_deficit": "$D_X$",
    "mean_nonzero_density": r"$\bar\omega$",
    "structural_detectability_rate": r"$\delta_{\rm det}$",
    "structural_exactness_rate": r"$\rho_{\rm exact}$",
    "semantic_survival_rate": r"$\rho_{\rm sem}$",
    "mean_abs_error": "MAE",
    "NMAE": "NMAE",
    "worst_abs_error": r"$\Delta_{\max}$",
    "NDelta_max": r"$N\Delta_{\max}$",
    "mean_normalization_steps": r"$\bar\kappa$",
    "p99_normalization_steps": r"$p_{99}(\kappa)$",
    "max_normalization_steps": r"$\kappa_{\max}$",
    "mean_propagation_depth": r"$\bar\pi$",
    "semantic": "All survival",
    "semantic_and_exact": "Exact repair",
    "semantic_without_exact": "Non-exact repair",
    "arithmetic_exactness_rate": "Exactness",
    "overflow_rate": "Overflow",
    "truncation_rate": "Trunc.",
    "canonicalization_success_rate": "Success",
    "guard_digits": "$g$",
    "no_overflow_trials": r"$N_{\rm audit}$",
    "workspace_error": "Max workspace",
    "max_extended_error_no_overflow": "Max workspace",
    "tail_scale": "Tail scale",
    "ratio": "Ratio",
    "max_projected_error_no_overflow": "Max stored",
    "total_corruptions": "Injections",
    "semantic_survival_count": "Survivals",
    "placements": "Plac.",
    "injections": "Inj.",
    "interior": "Int.",
    "boundary": "Bd.",
    "rewrite": "Rewrite",
    "overflow": "O",
    "truncation": "T",
}


def display_cell(column, value, row, stem):
    if column == "system":
        return LABELS[value]
    if column.endswith(("_g0", "_g16")):
        column = column.rsplit("_g", 1)[0]
    if column == "mean_normalization_steps":
        burst = stem == "supplementary_table_S4" or row.get("channel") == "Burst"
        return f"{value:.3f}" if burst else f"{value:.2f}"
    if column == "mean_propagation_depth":
        return f"{value:.3f}"
    if column in ("mean_abs_error", "worst_abs_error"):
        return f"{value:.2f}"
    if column in ("NMAE", "NDelta_max"):
        return f"{value:.5f}"
    if column == "workspace_error" and row["workspace_error_basis"] == "exact value-key audit":
        return "0 (exact)"
    if column == "ratio" and value >= 0.001:
        return f"{value:.3f}"
    if column in (
        "workspace_error",
        "max_extended_error_no_overflow",
        "tail_scale",
        "max_projected_error_no_overflow",
        "ratio",
    ) or (column == "codebook_sparsity" and 0 < value < 0.0001):
        return f"{value:.2e}"
    if column == "canonicalization_success_rate" or (
        stem.endswith("_S7") and column.endswith("_rate")
    ):
        return f"{value:.3f}"
    if column.endswith("_rate") or column in (
        "normalized_deficit",
        "codebook_sparsity",
        "capacity_bits_per_digit",
        "mean_nonzero_density",
    ):
        return f"{value:.4f}"
    if column in ("p99_normalization_steps", "max_normalization_steps"):
        return str(int(value))
    return str(value)


def tex_header(column):
    column = column.removeprefix("single_").removeprefix("burst_")
    if "_g" in column and column.endswith(("_g0", "_g16")):
        metric, g = column.rsplit("_g", 1)
        title = "Eq." if metric == "arithmetic_exactness_rate" else HEADINGS[metric]
        return r"\shortstack{" + title + r"\\$g=" + g + "$}"
    return HEADINGS[column]


def tex_cell(value):
    if value in TEX_LABELS:
        return TEX_LABELS[value]
    if " -> " in value:
        return "$" + value.replace(" -> ", r"\to ") + "$"
    if re.fullmatch(r"[0-9.]+e[+-]?\d+", value):
        mantissa, power = value.split("e")
        return rf"${mantissa}\times 10^{{{int(power)}}}$"
    return value.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def render_tex(frame, stem, description):
    # Table 5 encodes the basis in "0 (exact)". Keep the provenance column in CSV and Markdown.
    cols = [col for col in frame.columns if col != "workspace_error_basis"]
    alignment = "".join("l" if col in ("system", "channel", "rewrite") else "r" for col in cols)
    spacing = 2 if len(cols) >= 9 else 3.5
    lines = [
        "% " + description,
        r"\begingroup",
        r"\footnotesize",
        rf"\setlength{{\tabcolsep}}{{{spacing}pt}}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}" + alignment + r"@{}}",
        r"\hline",
        " & ".join(map(tex_header, cols)) + r" \\",
        r"\hline",
    ]
    for row in frame.to_dict("records"):
        cells = [tex_cell(display_cell(col, row[col], row, stem)) for col in cols]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}%", r"\endgroup%"])
    return "\n".join(lines) + "\n"


def export_table(df, destination, stem, description):
    folder = destination / "tables"
    df.to_csv(folder / f"{stem}.csv", index=False, lineterminator="\n")
    rows = [
        [display_cell(c, row[c], row, stem) for c in df.columns] for row in df.to_dict("records")
    ]
    lines = [
        "# " + stem,
        "",
        description,
        "",
        "The CSV stores unrounded values.",
        "",
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    (folder / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / f"{stem}.tex").write_text(render_tex(df, stem, description), encoding="utf-8")
