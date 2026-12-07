import numpy as np
import pytest

from avito.metrics import rmse


@pytest.mark.skip(reason="TODO(student): remove after implementing rmse()")
def test_rmse_known_value():
    # TODO(student): pick y_true and y_pred where you can count RMSE by hand
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([0.0, 0.0])
    assert rmse(y_true, y_pred) == pytest.approx(...)
