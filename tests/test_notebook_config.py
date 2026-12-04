"""Notebook exclusions and data-driven family representatives."""

from __future__ import annotations

import pandas as pd

from src.visualizations import experiment_plots
from src.visualizations.experiment_plots import (
    _notebook_config_path,
    _notebook_method_filters,
    bias_comparison_methods,
    champion_methods,
    ranked_foundation_methods,
    excluded_methods,
)


class TestNotebookConfig:

    def test_config_file_exists_and_parses(self):
        assert _notebook_config_path().exists()
        cfg = _notebook_method_filters()
        assert set(cfg["exclude"]) >= {"pd", "lgd"}

    def test_exclude_lists_are_string_lists(self):
        for task in ("pd", "lgd"):
            excl = excluded_methods(task)
            assert isinstance(excl, list)
            assert all(isinstance(m, str) for m in excl)

    def test_champion_lists(self, monkeypatch):
        scores = pd.DataFrame({
            "causilo": [9, 9, 9, 0, 0], "tabpfn_v3_5": [8] * 5,
            "tabicl": [12, 12, 12, 12, None], "tabfm": [11] * 5,
            "catboost": [6] * 5, "lightgbm": [6, 6, 6, 7, 7],
            "mlp": [4] * 5, "t2gformer": [4] * 5, "knn": [10] * 5,
        })
        for task, baseline in (("pd", "LogReg"), ("lgd", "LinearRegression")):
            monkeypatch.setattr(experiment_plots, "excluded_methods", lambda _, b=baseline: ["tabfm", b])
            expected = ["tabpfn_v3_5", "lightgbm", "mlp", baseline]
            panel = scores.assign(**{baseline: 1})
            assert champion_methods(task, panel) == expected
            assert champion_methods(task, panel.iloc[::-1, ::-1]) == expected
            assert champion_methods(task, pd.DataFrame()) == [baseline]

    def test_top_three_use_median_for_equal_means_and_keep_versions(self, monkeypatch):
        monkeypatch.setattr(experiment_plots, "excluded_methods", lambda _: [])
        scores = pd.DataFrame({
            "tabpfn_v3_5": [4, 4, 1], "tabpfn_v3": [3, 3, 3],
            "causilo": [2, 2, 4], "kumo_tabular": [1, 1, 2], "tabfm": [9, 9, None],
        })
        expected = ["tabpfn_v3_5", "tabpfn_v3", "causilo"]
        for task, baseline in (("pd", "LogReg"), ("lgd", "LinearRegression")):
            assert ranked_foundation_methods(task, scores) == expected
            assert champion_methods(task, scores) == [expected[0], baseline]
            assert bias_comparison_methods(task, scores) == (*expected, "catboost", baseline)

    def test_unknown_task_is_empty(self):
        assert excluded_methods("nope") == []
        assert champion_methods("nope") == []
