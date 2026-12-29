from types import SimpleNamespace

import pandas as pd

from edisgo.opf import timeseries_reduction
from edisgo.opf.powermodels_opf import _merge_opf_time_frames, _with_freq
from edisgo.opf.timeseries_reduction import get_steps_curtailment
from edisgo.opf.timeseries_reduction import get_steps_storage


def test_with_freq_handles_two_step_interval():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-01 02:00"])

    assert list(_with_freq(index)) == list(index)


def test_merge_opf_time_frames_keeps_first_interval_columns():
    timeindex = pd.date_range("2024-01-01", periods=4, freq="h")
    first = pd.DataFrame({"a": [1.0, 2.0]}, index=timeindex[:2])
    second = pd.DataFrame(
        {"a": [3.0, 4.0], "b": [5.0, 6.0]}, index=timeindex[2:]
    )
    empty = SimpleNamespace(_attributes=lambda: [])
    opf_results = SimpleNamespace(
        slack_generator_t=pd.DataFrame(),
        hv_requirement_slacks_t=pd.DataFrame(),
        lines_t=empty,
        heat_storage_t=empty,
        grid_slacks_t=empty,
        battery_storage_t=empty,
    )
    snapshots = [
        {
            "slack_generator_t": pd.DataFrame(),
            "hv_requirement_slacks_t": first,
            "lines_t": {},
            "heat_storage_t": {},
            "grid_slacks_t": {},
            "battery_storage_t": {},
        },
        {
            "slack_generator_t": pd.DataFrame(),
            "hv_requirement_slacks_t": second,
            "lines_t": {},
            "heat_storage_t": {},
            "grid_slacks_t": {},
            "battery_storage_t": {},
        },
    ]

    _merge_opf_time_frames(opf_results, snapshots)

    merged = opf_results.hv_requirement_slacks_t
    assert list(merged.columns) == ["a"]
    assert list(merged["a"]) == [1.0, 2.0, 3.0, 4.0]


def test_get_steps_storage_combines_critical_timesteps(monkeypatch):
    timeindex = pd.date_range("2024-01-01", periods=8, freq="h")
    crit_nodes = pd.DataFrame({"time_index": [timeindex[0]]})
    crit_lines = pd.DataFrame({"time_index": [timeindex[0], timeindex[5]]})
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

    assert list(steps) == list(timeindex[[0, 1, 4, 5, 6]])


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

    assert list(steps) == list(timeindex[[0, 1, 3]])
