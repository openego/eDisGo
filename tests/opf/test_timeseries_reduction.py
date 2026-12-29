from types import SimpleNamespace

import pandas as pd

from edisgo.opf import timeseries_reduction
from edisgo.opf.timeseries_reduction import get_steps_curtailment
from edisgo.opf.timeseries_reduction import get_steps_storage


def test_get_steps_storage_combines_critical_timesteps(monkeypatch):
    timeindex = pd.date_range("2024-01-01", periods=8, freq="h")
    crit_nodes = pd.DataFrame({"time_index": [timeindex[2]]})
    crit_lines = pd.DataFrame({"time_index": [timeindex[2], timeindex[5]]})
    monkeypatch.setattr(
        timeseries_reduction.check_tech_constraints,
        "voltage_issues",
        lambda *args, **kwargs: crit_nodes,
    )
    monkeypatch.setattr(
        timeseries_reduction.check_tech_constraints,
        "mv_line_max_relative_overload",
        lambda edisgo_obj: crit_lines,
    )
    edisgo_obj = SimpleNamespace(
        results=SimpleNamespace(i_res=object()),
        timeseries=SimpleNamespace(timeindex=timeindex),
    )

    steps = get_steps_storage(edisgo_obj, window=1)

    assert set(steps) == set(timeindex[[1, 2, 3, 4, 5, 6]])


def test_get_steps_curtailment_combines_selected_timesteps(monkeypatch):
    timeindex = pd.date_range("2024-01-01", periods=8, freq="h")
    monkeypatch.setattr(
        timeseries_reduction,
        "_scored_critical_loading",
        lambda edisgo_obj: pd.Series([2.0, 1.0], index=timeindex[[0, 1]]),
    )
    monkeypatch.setattr(
        timeseries_reduction,
        "_scored_critical_overvoltage",
        lambda edisgo_obj: pd.Series([2.0, 1.0], index=timeindex[[1, 2]]),
    )
    monkeypatch.setattr(
        timeseries_reduction,
        "get_steps_storage",
        lambda edisgo_obj, window: timeindex[[3]],
    )
    edisgo_obj = SimpleNamespace(results=SimpleNamespace(i_res=object()))

    steps = get_steps_curtailment(edisgo_obj, percentage=0.5)

    assert set(steps) == set(timeindex[[0, 1, 3]])
