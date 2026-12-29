"""Numerical definitions shared by the publication and supplementary plots."""

from math import sqrt

import numpy as np
import pandas as pd

# A_W(t) = A_{W-1}(t) + t A_{W-2}(t) counts no-11 words by their number
# of ones. For uniform words the limiting density is lambda'(1)/lambda(1).
PHI = (1 + sqrt(5)) / 2
PHI_NONZERO_DENSITY = 1 / (PHI + 2)


def compute_tail_distribution(histogram: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Pr[K >= s] even at integer thresholds absent from the sample."""
    ordered = histogram.sort_values("steps")
    if ordered.empty:
        raise ValueError("An empirical tail requires at least one observation")
    support = np.arange(int(ordered.steps.max()) + 1)
    tail = np.array([ordered.loc[ordered.steps >= k, "probability"].sum() for k in support])
    return support, tail
