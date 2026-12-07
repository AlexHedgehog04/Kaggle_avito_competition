"""Competition metric.

Mode «Пишу я»: the student implements rmse() and the test in tests/test_metrics.py.
"""

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error. Predictions are clipped to [0, 1] first."""
    # TODO(student): implement, then make tests/test_metrics.py pass
    raise NotImplementedError
