import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from dython.model_utils import metric_graph


Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1])
Y_PRED = np.array([0.1, 0.2, 0.3, 0.6, 0.55, 0.7, 0.8, 0.9])


@pytest.mark.parametrize("method", ["geo", "youden_j"])
def test_roc_optimal_threshold(method):
    """At 0.7 the curve is at (0, 0.75), the best point for both methods"""
    metrics = metric_graph(Y_TRUE, Y_PRED, metric="roc", plot=False)["metrics"]

    assert metrics[method]["val"] == pytest.approx(0.7)
    assert metrics[method]["x"] == pytest.approx(0.0)
    assert metrics[method]["y"] == pytest.approx(0.75)


def test_roc_optimal_threshold_mark_is_drawn_on_the_optimal_point():
    ax = metric_graph(Y_TRUE, Y_PRED, metric="roc", plot=False)["ax"]

    marks = [
        (line.get_xdata()[0], line.get_ydata()[0])
        for line in ax.get_lines()
        if line.get_marker() in ("o", "x")
    ]
    assert marks == [(0.0, 0.75), (0.0, 0.75)]


def test_pr_optimal_threshold():
    """At 0.55 all positives are found, with one false positive"""
    metrics = metric_graph(Y_TRUE, Y_PRED, metric="pr", plot=False)["metrics"]

    assert metrics["geo"]["val"] == pytest.approx(0.55)
    assert metrics["geo"]["x"] == pytest.approx(1.0)
    assert metrics["geo"]["y"] == pytest.approx(0.8)
