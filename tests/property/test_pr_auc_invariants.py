"""Property-based tests for ``compute_pr_auc`` as average precision (#130).

For any probabilities in [0, 1], tied or not, and labels holding both classes:

1. ``pr_auc`` equals scikit-learn's ``average_precision_score``.
2. Reordering the rows, labels with their probabilities, changes neither ``pr_auc`` nor
   ``precision_at_50_recall``.

Release 2.5.0 returned a trapezoidal area, which fails 1 (0.5244 against 0.5979 on the
audit's case of 40 rows).
"""

from __future__ import annotations

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from sklearn.metrics import average_precision_score

from temporalcv.metrics.event import compute_pr_auc

# A few values, so that most draws hold ties, mixed with any probability.
_PROBABILITY = st.one_of(
    st.sampled_from([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
_ROWS = st.lists(st.tuples(_PROBABILITY, st.integers(0, 1)), min_size=2, max_size=60)


def _arrays(rows: list[tuple[float, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and labels, with both classes present."""
    probs = np.array([p for p, _ in rows], dtype=np.float64)
    labels = np.array([y for _, y in rows], dtype=np.float64)
    assume(0 < labels.sum() < len(labels))
    return probs, labels


@settings(max_examples=300, deadline=None)
@given(rows=_ROWS)
def test_equals_average_precision(rows: list[tuple[float, int]]) -> None:
    probs, labels = _arrays(rows)

    expected = average_precision_score(labels, probs)

    assert abs(compute_pr_auc(pred_probs=probs, actual_binary=labels).pr_auc - expected) <= 1e-12


@settings(max_examples=100, deadline=None)
@given(rows=_ROWS, data=st.data())
def test_the_order_of_the_rows_changes_nothing(
    rows: list[tuple[float, int]], data: st.DataObject
) -> None:
    probs, labels = _arrays(rows)
    order = np.array(data.draw(st.permutations(range(len(rows)))), dtype=np.intp)

    first = compute_pr_auc(pred_probs=probs, actual_binary=labels)
    reordered = compute_pr_auc(pred_probs=probs[order], actual_binary=labels[order])

    assert reordered.pr_auc == first.pr_auc
    assert reordered.precision_at_50_recall == first.precision_at_50_recall
