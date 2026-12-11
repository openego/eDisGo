import copy
import io
import json
import signal

import numpy as np
import pandas as pd
import pytest

from edisgo import EDisGo
from edisgo.opf.powermodels_opf import pm_optimize
from edisgo.tools.tools import (
    aggregate_district_heating_components,
    reduce_timeseries_data_to_given_timeindex,
)


class TestPowerModelsOPF:
    @classmethod
    def setup_class(self):
        self.edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        self.edisgo.set_time_series_worst_case_analysis()
        self.edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector="individual_heating",
            ts_active_power=pd.Series(
                index=self.edisgo.timeseries.timeindex,
                data=[1.0 / 5, 2.0 / 6, 2.0 / 5, 1.0 / 6],
            ),
            ts_reactive_power="default",
            bus=self.edisgo.topology.buses_df.index[26],
            p_set=2,
        )
        self.edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector="individual_heating",
            ts_active_power=pd.Series(
                index=self.edisgo.timeseries.timeindex,
                data=[2.0 / 7.0, 4.0 / 8.0, 3.0 / 7.0, 3.0 / 8.0],
            ),
            ts_reactive_power="default",
            bus=self.edisgo.topology.buses_df.index[30],
            p_set=3,
        )
        self.edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector="district_heating_resistive_heater",
            district_heating_id="grid1",
            ts_active_power=pd.Series(
                index=self.edisgo.timeseries.timeindex,
                data=[2.0, 8.0, 3.0, 3.0],
            ),
            ts_reactive_power="default",
            bus=self.edisgo.topology.buses_df.index[27],
            p_set=2,
        )
        self.edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector="district_heating",
            district_heating_id="grid1",
            ts_active_power=pd.Series(
                index=self.edisgo.timeseries.timeindex,
                data=[2.0 / 7.0, 8.0 / 2.0, 3.0 / 7.0, 3.0 / 8.0],
            ),
            ts_reactive_power="default",
            bus=self.edisgo.topology.buses_df.index[27],
            p_set=3,
        )

        # add heat pump, electromobility, overlying grid dummy data
        self.edisgo.heat_pump.cop_df = pd.DataFrame(
            data={
                "Heat_Pump_LVGrid_3_individual_heating_1": [5.0, 6.0, 5.0, 6.0],
                "Heat_Pump_LVGrid_5_individual_heating_1": [7.0, 8.0, 7.0, 8.0],
                "Heat_Pump_MVGrid_1_district_heating_resistive_heater_1": [
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                ],
                "Heat_Pump_MVGrid_1_district_heating_2": [7.0, 2.0, 7.0, 8.0],
            },
            index=self.edisgo.timeseries.timeindex,
        )
        self.edisgo.heat_pump.heat_demand_df = pd.DataFrame(
            data={
                "Heat_Pump_LVGrid_3_individual_heating_1": [1.0, 2.0, 2.0, 1.0],
                "Heat_Pump_LVGrid_5_individual_heating_1": [2.0, 4.0, 3.0, 3.0],
                "Heat_Pump_MVGrid_1_district_heating_2": [2.0, 8.0, 3.0, 3.0],
                "Heat_Pump_MVGrid_1_district_heating_resistive_heater_1": [
                    2.0,
                    8.0,
                    3.0,
                    3.0,
                ],
            },
            index=self.edisgo.timeseries.timeindex,
        )
        self.edisgo.heat_pump.thermal_storage_units_df = pd.DataFrame(
            data={
                "capacity": [4, 8, 8],
                "efficiency": [1, 1, 1],
            },
            index=self.edisgo.heat_pump.heat_demand_df.columns[:-1],
        )
        aggregate_district_heating_components(self.edisgo)
        self.edisgo.apply_heat_pump_operating_strategy()
        self.edisgo.add_component(
            comp_type="load",
            type="charging_point",
            ts_active_power=pd.Series(
                index=self.edisgo.timeseries.timeindex, data=[0.5, 0.5, 0.5, 0.5]
            ),
            ts_reactive_power="default",
            bus=self.edisgo.topology.buses_df.index[32],
            p_set=3,
        )

        flex_bands = {
            "lower_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [0, 0, 1, 2]},
                index=self.edisgo.timeseries.timeindex,
            ),
            "upper_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [1, 2, 2, 3]},
                index=self.edisgo.timeseries.timeindex,
            ),
            "upper_power": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [1, 1, 2, 1]},
                index=self.edisgo.timeseries.timeindex,
            ),
        }
        self.edisgo.electromobility.flexibility_bands = flex_bands
        self.edisgo.dsm.p_min = pd.DataFrame(
            data={
                "Load_retail_MVGrid_1_Load_aggregated_retail_MVGrid_1_1": [
                    -0.3,
                    -0.3,
                    -0.3,
                    -0.3,
                ],
                "Load_industrial_LVGrid_5_1": [-0.07, -0.07, -0.07, -0.07],
            },
            index=self.edisgo.timeseries.timeindex,
        )
        self.edisgo.dsm.p_max = pd.DataFrame(
            data={
                "Load_retail_MVGrid_1_Load_aggregated_retail_MVGrid_1_1": [
                    0.3,
                    0.3,
                    0.3,
                    0.3,
                ],
                "Load_industrial_LVGrid_5_1": [0.07, 0.07, 0.07, 0.07],
            },
            index=self.edisgo.timeseries.timeindex,
        )
        self.edisgo.dsm.e_min = pd.DataFrame(
            data={
                "Load_retail_MVGrid_1_Load_aggregated_retail_MVGrid_1_1": [
                    -0.3,
                    -0.4,
                    -0.5,
                    -0.4,
                ],
                "Load_industrial_LVGrid_5_1": [-0.07, -0.07, -0.07, -0.07],
            },
            index=self.edisgo.timeseries.timeindex,
        )
        self.edisgo.dsm.e_max = pd.DataFrame(
            data={
                "Load_retail_MVGrid_1_Load_aggregated_retail_MVGrid_1_1": [
                    0.3,
                    0.5,
                    0.5,
                    0.4,
                ],
                "Load_industrial_LVGrid_5_1": [0.07, 0.1, 0.09, 0.07],
            },
            index=self.edisgo.timeseries.timeindex,
        )

        # add overlying grid dummy data
        for attr in [
            "dsm_active_power",
            "electromobility_active_power",
            "heat_pump_decentral_active_power",
            "heat_pump_central_active_power",
            "renewables_curtailment",
            "storage_units_active_power",
            "feedin_district_heating",
        ]:
            if attr == "dsm_active_power":
                data = [0.1, -0.1, -0.1, 0.1]
            elif attr == "electromobility_active_power":
                data = [0.4, 0.5, 0.5, 0.6]
            elif attr in [
                "heat_pump_decentral_active_power",
                "heat_pump_central_active_power",
            ]:
                data = [0.5, 0.85, 0.85, 0.55]
            elif attr == "storage_units_active_power":
                data = [-0.35, -0.35, 0.35, 0.35]
            elif attr == "renewables_curtailment":
                data = [0, 0, 0.1, 0.1]

            if attr == "feedin_district_heating":
                df = pd.DataFrame(
                    index=self.edisgo.timeseries.timeindex,
                    columns=["grid1"],
                    data=[1.0, 2.0, 1.0, 2.0],
                )
            else:
                df = pd.Series(
                    index=self.edisgo.timeseries.timeindex,
                    data=data,
                )
            setattr(
                self.edisgo.overlying_grid,
                attr,
                df,
            )

    @pytest.mark.runonlinux
    @pytest.mark.parametrize("opf_version", [1, 3])
    def test_pm_optimize_heat_balance_slacks_unused(self, opf_version):
        # The heat pumps and heat storage units of the fixture can cover the heat
        # demand, so the heat balance slacks stay unused and the heat demand is
        # covered by power drawn from the grid.
        edisgo = copy.deepcopy(self.edisgo)
        pm_optimize(
            edisgo,
            opf_version=opf_version,
            silence_moi=True,
            method="nc",
            flexible_hps=edisgo.heat_pump.thermal_storage_units_df.index.values,
        )
        assert edisgo.opf_results.status == "LOCALLY_SOLVED"
        hp_slack = edisgo.opf_results.grid_slacks_t.hp_operation_slack
        hs_slack = edisgo.opf_results.heat_storage_t.p_slack
        assert not hp_slack.empty
        assert (hp_slack.abs() < 1e-4).all().all()
        assert (hs_slack.abs() < 1e-4).all().all()

    @pytest.mark.runonlinux
    def test_pm_optimize_heat_balance_slacks_warning(self, caplog):
        # A heat demand far above what heat pump and heat storage can supply is
        # covered by the heat pump operation slack, and a warning names the heat
        # pump.
        edisgo = copy.deepcopy(self.edisgo)
        hp = edisgo.heat_pump.thermal_storage_units_df.index[0]
        edisgo.heat_pump.heat_demand_df[hp] *= 100
        with caplog.at_level("WARNING"):
            pm_optimize(
                edisgo,
                silence_moi=True,
                method="nc",
                flexible_hps=edisgo.heat_pump.thermal_storage_units_df.index.values,
            )
        assert edisgo.opf_results.status == "LOCALLY_SOLVED"
        assert edisgo.opf_results.grid_slacks_t.hp_operation_slack[hp].max() > 1e-4
        assert "heat pump operation slack 'phps2'" in caplog.text
        assert f"  {hp}: " in caplog.text

    @pytest.mark.runonlinux
    def test_pm_optimize(self):
        # OPF with all flexibilities but without overlying grid constraints
        pm_optimize(
            self.edisgo,
            opf_version=2,
            silence_moi=True,
            method="nc",
            flexible_cps=np.array(["Charging_Point_LVGrid_6_1"]),
            flexible_hps=self.edisgo.heat_pump.thermal_storage_units_df.index.values,
            flexible_loads=self.edisgo.dsm.e_min.columns.values,
            flexible_storage_units=self.edisgo.topology.storage_units_df.index.values,
        )

        assert np.isclose(
            np.round(self.edisgo.opf_results.slack_generator_t.pg.iloc[-1], 3),
            -20.683,
            atol=1e-3,
        )
        assert np.isclose(
            np.round(
                self.edisgo.opf_results.heat_storage_t.p[
                    "Heat_Pump_LVGrid_3_individual_heating_1"
                ].iloc[-1],
                3,
            ),
            0,
            atol=1e-3,
        )
        assert np.isclose(
            np.round(
                self.edisgo.timeseries.loads_active_power.Charging_Point_LVGrid_6_1.iloc[
                    -1
                ],
                3,
            ),
            0.761,
            atol=1e-3,
        )
        assert np.isclose(
            np.round(
                self.edisgo.timeseries.loads_active_power[
                    "Heat_Pump_LVGrid_5_individual_heating_1"
                ].iloc[-1],
                3,
            ),
            0.375,
            atol=1e-3,
        )
        assert np.isclose(
            np.round(
                self.edisgo.timeseries.storage_units_active_power.Storage_1.iloc[-1], 3
            ),
            0.16,
            atol=1e-3,
        )
        assert np.isclose(
            np.round(
                self.edisgo.timeseries.loads_active_power[
                    "Load_retail_MVGrid_1_Load_aggregated_retail_MVGrid_1_1"
                ].iloc[-1],
                3,
            ),
            0.031 + 0.193,
            atol=1e-3,
        )
        assert self.edisgo.opf_results.status == "LOCALLY_SOLVED"

        # OPF with all flexibilities and including overlying grid constraints
        self.setup_class()
        pm_optimize(
            self.edisgo,
            opf_version=4,
            silence_moi=True,
            method="nc",
            flexible_cps=np.array(["Charging_Point_LVGrid_6_1"]),
            flexible_hps=self.edisgo.heat_pump.thermal_storage_units_df.index.values,
            flexible_loads=self.edisgo.dsm.e_min.columns.values,
            flexible_storage_units=self.edisgo.topology.storage_units_df.index.values,
        )

        assert min(
            np.unique(
                np.isclose(
                    self.edisgo.overlying_grid.heat_pump_central_active_power.values
                    + (
                        self.edisgo.overlying_grid.heat_pump_decentral_active_power
                    ).values,
                    self.edisgo.timeseries.loads_active_power[
                        self.edisgo.heat_pump.cop_df.columns.values
                    ]
                    .sum(axis=1)
                    .values
                    + self.edisgo.opf_results.hv_requirement_slacks_t.hp.values,
                    atol=1e-3,
                )
            )
        )

        assert min(
            np.unique(
                np.isclose(
                    self.edisgo.overlying_grid.electromobility_active_power.values,
                    self.edisgo.timeseries.loads_active_power[
                        "Charging_Point_LVGrid_6_1"
                    ].values
                    + self.edisgo.opf_results.hv_requirement_slacks_t.cp.values,
                    atol=1e-3,
                )
            )
        )

        assert min(
            np.unique(
                np.isclose(
                    self.edisgo.overlying_grid.storage_units_active_power.values,
                    self.edisgo.timeseries.storage_units_active_power.sum(axis=1).values
                    + self.edisgo.opf_results.hv_requirement_slacks_t.storage.values,
                    atol=1e-3,
                )
            )
        )


class TestContiguousIntervals:
    def test_contiguous_index_is_one_interval(self):
        from edisgo.opf.powermodels_opf import _contiguous_intervals

        ti = pd.date_range("2035-01-01", periods=48, freq="h")
        result = _contiguous_intervals(ti)
        assert len(result) == 1 and result[0].equals(ti)

    def test_two_disconnected_intervals(self):
        from edisgo.opf.powermodels_opf import _contiguous_intervals

        a = pd.date_range("2035-01-01", periods=24, freq="h")
        b = pd.date_range("2035-07-01", periods=24, freq="h")
        result = _contiguous_intervals(a.union(b))
        assert len(result) == 2
        assert result[0].equals(a) and result[1].equals(b)

    def test_freq_restored_on_freqless_index(self):
        from edisgo.opf.powermodels_opf import _contiguous_intervals

        idx = pd.DatetimeIndex(pd.date_range("2035-01-01", periods=48, freq="h").values)
        assert idx.freq is None
        result = _contiguous_intervals(idx)
        assert len(result) == 1 and result[0].freq is not None

    def test_single_and_empty(self):
        from edisgo.opf.powermodels_opf import _contiguous_intervals

        assert len(_contiguous_intervals(pd.date_range("2035-01-01", periods=1))) == 1
        assert _contiguous_intervals(pd.DatetimeIndex([])) == []


class TestMergeOpfTimeFrames:
    @staticmethod
    def _empty_snapshot(opf, slack_generator_t):
        return {
            "slack_generator_t": slack_generator_t,
            "hv_requirement_slacks_t": pd.DataFrame(),
            "lines_t": {k: pd.DataFrame() for k in opf.lines_t._attributes()},
            "heat_storage_t": {
                k: pd.DataFrame() for k in opf.heat_storage_t._attributes()
            },
            "grid_slacks_t": {
                k: pd.DataFrame() for k in opf.grid_slacks_t._attributes()
            },
            "battery_storage_t": {
                k: pd.DataFrame() for k in opf.battery_storage_t._attributes()
            },
        }

    def test_flat_frame_concatenated_and_sorted(self):
        from edisgo.opf.powermodels_opf import _merge_opf_time_frames
        from edisgo.opf.results.opf_result_class import OPFResults

        opf = OPFResults()
        a = pd.DataFrame({"x": [1.0]}, index=pd.date_range("2035-01-01", periods=1))
        b = pd.DataFrame({"x": [2.0]}, index=pd.date_range("2035-07-01", periods=1))
        _merge_opf_time_frames(
            opf, [self._empty_snapshot(opf, a), self._empty_snapshot(opf, b)]
        )
        assert len(opf.slack_generator_t) == 2
        assert list(opf.slack_generator_t["x"]) == [1.0, 2.0]


class TestPmOptimizeIntervalSplit:
    """pm_optimize's multi-interval split, with the single-interval OPF stubbed
    (no Julia/DB). Patches powermodels_opf._pm_optimize_single."""

    @pytest.fixture
    def edisgo_obj(self):
        e = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        e.set_timeindex(pd.date_range("2011-01-01", periods=24, freq="h"))
        return e

    def test_single_interval_calls_once_with_freq(self, edisgo_obj, monkeypatch):
        import edisgo.opf.powermodels_opf as pmo

        ti = pd.DatetimeIndex(pd.date_range("2011-01-01", periods=24, freq="h").values)
        assert ti.freq is None
        edisgo_obj.set_timeindex(ti)
        seen = []
        monkeypatch.setattr(
            pmo,
            "_pm_optimize_single",
            lambda e, **kw: seen.append(e.timeseries.timeindex.freq),
        )
        pmo.pm_optimize(edisgo_obj)
        assert seen == [pd.tseries.frequencies.to_offset("h")]

    def test_two_intervals_run_separately_and_restore(self, edisgo_obj, monkeypatch):
        import edisgo.opf.powermodels_opf as pmo

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        full = a.union(b)
        edisgo_obj.set_timeindex(full)
        seen = []

        def fake_single(e, **kw):
            seen.append(e.timeseries.timeindex)
            e.opf_results.status = "OPTIMAL"
            e.opf_results.solver = "Gurobi"
            e.opf_results.solution_time = 1.0

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        pmo.pm_optimize(edisgo_obj)
        assert len(seen) == 2 and seen[0].equals(a) and seen[1].equals(b)
        assert edisgo_obj.timeseries.timeindex.equals(full)
        assert len(edisgo_obj.opf_results.interval_results) == 2
        assert edisgo_obj.opf_results.solution_time == 2.0
        assert edisgo_obj.opf_results.status == "OPTIMAL"

    def test_overlying_grid_state_restored(self, edisgo_obj, monkeypatch):
        import edisgo.opf.powermodels_opf as pmo

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        full = a.union(b)
        edisgo_obj.set_timeindex(full)
        edisgo_obj.overlying_grid.storage_units_soc = pd.Series(1.0, index=full)
        seen_types = []

        def fake_single(e, **kw):
            og = e.overlying_grid
            seen_types.append(type(og.storage_units_soc).__name__)
            og.storage_units_soc = pd.DataFrame(
                0.0, index=e.timeseries.timeindex, columns=["s1"]
            )
            e.opf_results.status = "OPTIMAL"

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        pmo.pm_optimize(edisgo_obj)
        assert seen_types == ["Series", "Series"]
        assert isinstance(edisgo_obj.overlying_grid.storage_units_soc, pd.Series)

    def test_reactive_power_restored(self, edisgo_obj, monkeypatch):
        import edisgo.opf.powermodels_opf as pmo

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        full = a.union(b)
        edisgo_obj.set_timeindex(full)
        gen = edisgo_obj.topology.generators_df.index[0]
        edisgo_obj.timeseries._generators_reactive_power = pd.DataFrame(
            0.0, index=full, columns=[gen]
        )
        seen_ok = []

        def fake_single(e, **kw):
            ti = e.timeseries.timeindex
            q = e.timeseries.generators_reactive_power
            seen_ok.append(not q.empty and q.index.equals(ti))
            e.timeseries._generators_reactive_power = pd.DataFrame(
                0.0, index=ti, columns=[gen]
            )
            e.opf_results.status = "OPTIMAL"

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        pmo.pm_optimize(edisgo_obj)
        assert seen_ok == [True, True]
        assert edisgo_obj.timeseries._generators_reactive_power.index.equals(full)

    def test_infeasible_interval_stores_report_and_raises(
        self, edisgo_obj, monkeypatch
    ):
        import edisgo.opf.powermodels_opf as pmo

        from edisgo.flex_opt.exceptions import InfeasibleModelError

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        full = a.union(b)
        edisgo_obj.set_timeindex(full)

        def fake_single(e, **kw):
            if e.timeseries.timeindex[0] == a[0]:
                e.opf_results.status = "OPTIMAL"
                e.opf_results.solution_time = 1.0
            else:
                raise InfeasibleModelError("stub", status="NUMERICAL_ERROR")

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        with pytest.raises(InfeasibleModelError, match="NUMERICAL_ERROR"):
            pmo.pm_optimize(edisgo_obj)
        report = edisgo_obj.opf_results.interval_results
        assert len(report) == 2
        assert report[0]["status"] == "OPTIMAL"
        assert report[0]["error"] is None
        assert report[1]["status"] == "NUMERICAL_ERROR"
        assert report[1]["error"] == "stub"
        assert edisgo_obj.opf_results.status == "NUMERICAL_ERROR"
        assert edisgo_obj.timeseries.timeindex.equals(full)

    def test_process_failure_is_not_reported_as_infeasible(
        self, edisgo_obj, monkeypatch
    ):
        import edisgo.opf.powermodels_opf as pmo

        from edisgo.flex_opt.exceptions import InfeasibleModelError, OPFProcessError

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        edisgo_obj.set_timeindex(a.union(b))

        def fake_single(e, **kw):
            if e.timeseries.timeindex[0] == a[0]:
                raise InfeasibleModelError("stub", status="INFEASIBLE")
            raise OPFProcessError("killed", returncode=-9)

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        with pytest.raises(OPFProcessError, match="INFEASIBLE.*process_failed"):
            pmo.pm_optimize(edisgo_obj)
        report = edisgo_obj.opf_results.interval_results
        assert [e["status"] for e in report] == ["INFEASIBLE", "process_failed"]
        assert report[1]["error"] == "killed"

    def test_flex_inputs_narrowed_per_interval(self, edisgo_obj, monkeypatch):
        """Each interval's OPF must see its OWN overlying-grid requirements.

        Regression test for openego/eDisGo#762: set_timeindex only narrows
        TimeSeries.timeindex, so the overlying grid kept the full reduced index
        and to_powermodels read the first interval's values for every interval.
        """
        import edisgo.opf.powermodels_opf as pmo

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        full = a.union(b)
        edisgo_obj.set_timeindex(full)
        # distinguishable values per interval: 1.0 in week 1, 9.0 in week 2
        values = [1.0] * len(a) + [9.0] * len(b)
        edisgo_obj.overlying_grid.electromobility_active_power = pd.Series(
            values, index=full
        )
        edisgo_obj.overlying_grid.dsm_active_power = pd.Series(values, index=full)
        seen = []

        def fake_single(e, **kw):
            og = e.overlying_grid
            seen.append(
                {
                    "cp_values": sorted(og.electromobility_active_power.unique()),
                    "cp_len": len(og.electromobility_active_power),
                    "dsm_values": sorted(og.dsm_active_power.unique()),
                }
            )
            e.opf_results.status = "OPTIMAL"

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        pmo.pm_optimize(edisgo_obj)

        assert len(seen) == 2
        # each interval sees only its own value, over its own length
        assert seen[0]["cp_values"] == [1.0]
        assert seen[1]["cp_values"] == [9.0]
        assert seen[0]["cp_len"] == len(a)
        assert seen[1]["cp_len"] == len(b)
        assert seen[0]["dsm_values"] == [1.0]
        assert seen[1]["dsm_values"] == [9.0]
        # and the full reduced index is restored afterwards
        assert edisgo_obj.overlying_grid.electromobility_active_power.index.equals(full)
        assert edisgo_obj.timeseries.timeindex.equals(full)

    def test_dsm_and_heat_pump_narrowed_and_restored(self, edisgo_obj, monkeypatch):
        """DSM and heat-pump inputs are narrowed per interval and restored."""
        import edisgo.opf.powermodels_opf as pmo

        a = pd.date_range("2011-01-01", periods=24, freq="h")
        b = pd.date_range("2011-07-01", periods=24, freq="h")
        full = a.union(b)
        edisgo_obj.set_timeindex(full)
        values = [1.0] * len(a) + [9.0] * len(b)
        edisgo_obj.dsm.p_max = pd.DataFrame({"load1": values}, index=full)
        edisgo_obj.heat_pump.cop_df = pd.DataFrame({"hp1": values}, index=full)
        seen = []

        def fake_single(e, **kw):
            seen.append(
                {
                    "dsm": sorted(e.dsm.p_max["load1"].unique()),
                    "dsm_len": len(e.dsm.p_max),
                    "cop": sorted(e.heat_pump.cop_df["hp1"].unique()),
                    "cop_len": len(e.heat_pump.cop_df),
                }
            )
            e.opf_results.status = "OPTIMAL"

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        pmo.pm_optimize(edisgo_obj)

        assert len(seen) == 2
        assert seen[0]["dsm"] == [1.0] and seen[1]["dsm"] == [9.0]
        assert seen[0]["cop"] == [1.0] and seen[1]["cop"] == [9.0]
        assert seen[0]["dsm_len"] == len(a) and seen[1]["dsm_len"] == len(b)
        assert seen[0]["cop_len"] == len(a) and seen[1]["cop_len"] == len(b)
        # restored to the full reduced index
        assert edisgo_obj.dsm.p_max.index.equals(full)
        assert edisgo_obj.heat_pump.cop_df.index.equals(full)

    def test_heat_storage_built_for_every_interval(self, monkeypatch):
        """
        Critical time steps can reduce the time index to disconnected intervals.
        The thermal storage state of charge of the overlying grid then lacks the
        end-of-period step of every interval but the last, and the OPF input of
        each interval must still be built (openego/eDisGo#885).
        """
        import edisgo.opf.powermodels_opf as pmo

        timeindex = pd.date_range("2011-01-01", periods=8, freq="h")
        edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path, timeindex=timeindex)
        topo = edisgo.topology
        edisgo.set_time_series_manual(
            generators_p=pd.DataFrame(
                0.1, index=timeindex, columns=topo.generators_df.index
            ),
            loads_p=pd.DataFrame(0.1, index=timeindex, columns=topo.loads_df.index),
            storage_units_p=pd.DataFrame(
                0.0, index=timeindex, columns=topo.storage_units_df.index
            ),
        )
        edisgo.set_time_series_reactive_power_control()
        hps = [
            edisgo.add_component(
                comp_type="load",
                type="heat_pump",
                sector=sector,
                district_heating_id=district_heating_id,
                ts_active_power=pd.Series(0.1, index=timeindex),
                ts_reactive_power="default",
                bus=topo.buses_df.index[bus_i],
                p_set=1.0,
            )
            for sector, district_heating_id, bus_i in (
                ("individual_heating", None, 26),
                ("district_heating", 130, 27),
            )
        ]
        capacities = [2.0, 10.0]
        edisgo.heat_pump.cop_df = pd.DataFrame(3.0, index=timeindex, columns=hps)
        edisgo.heat_pump.heat_demand_df = pd.DataFrame(
            1.0, index=timeindex, columns=hps
        )
        edisgo.heat_pump.thermal_storage_units_df = pd.DataFrame(
            {"capacity": capacities, "efficiency": [1.0, 1.0]}, index=hps
        )
        # state of charge in p.u. as eTraGo gives it, incl. the end-of-period step
        soc = pd.Series(
            [i / 10 for i in range(9)],
            index=pd.date_range("2011-01-01", periods=9, freq="h"),
        )
        edisgo.overlying_grid.thermal_storage_units_decentral_soc = soc
        edisgo.overlying_grid.thermal_storage_units_central_soc = soc.to_frame("130")
        # two intervals, 00:00-02:00 and 05:00-07:00
        reduce_timeseries_data_to_given_timeindex(edisgo, timeindex[[0, 1, 2, 5, 6, 7]])
        built = []

        def fake_single(e, **kw):
            pm, _ = e.to_powermodels(flexible_hps=kw["flexible_hps"])
            built.append({s["name"]: s for s in pm["heat_storage"].values()})
            e.opf_results.status = "OPTIMAL"

        monkeypatch.setattr(pmo, "_pm_optimize_single", fake_single)
        pmo.pm_optimize(edisgo, flexible_hps=np.array(hps))

        assert len(built) == 2
        for hp, capacity in zip(hps, capacities):
            # state of charge in MWh at the start of each interval
            assert built[0][hp]["soc_initial"] == pytest.approx(capacity * 0.0)
            assert built[1][hp]["soc_initial"] == pytest.approx(capacity * 0.5)
            # the end-of-period step of the last interval is in the data
            assert built[1][hp]["soc_end"] == pytest.approx(capacity * 0.8)


class TestJuliaSubprocessArguments:
    """Arguments _pm_optimize_single hands to Main.jl, with the Julia process
    stubbed."""

    @pytest.fixture
    def julia_args(self, monkeypatch):
        import io

        import edisgo.opf.powermodels_opf as pmo

        calls = []

        class FakeProcess:
            def __init__(self, args, **kwargs):
                calls.append(args)
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("")
                self.returncode = None

            def poll(self):
                self.returncode = 1
                return self.returncode

        monkeypatch.setattr(pmo.subprocess, "Popen", FakeProcess)
        return calls

    @pytest.fixture
    def edisgo_obj(self, monkeypatch):
        e = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        e.set_timeindex(pd.date_range("2035-01-01", periods=4, freq="h"))
        monkeypatch.setattr(e, "to_powermodels", lambda **kw: ({"name": "grid"}, {}))
        return e

    @pytest.mark.parametrize("kwargs, expected", [({}, "8"), ({"threads": 4}, "4")])
    def test_threads_passed_to_julia(self, edisgo_obj, julia_args, kwargs, expected):
        from edisgo.flex_opt.exceptions import OPFProcessError

        with pytest.raises(OPFProcessError):
            edisgo_obj.pm_optimize(**kwargs)
        assert julia_args[0][-1] == expected


class _FakeJuliaProcess:
    """Stands in for the Julia subprocess: yields the given output lines, then
    ends with the given return code."""

    def __init__(self, lines, returncode):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(line + "\n" for line in lines))
        self._returncode = returncode
        self.returncode = None

    def poll(self):
        self.returncode = self._returncode
        return self.returncode


class TestJuliaProcessFailure:
    """_pm_optimize_single tells solver results apart from a failed Julia
    process. Julia, to_powermodels and the mesh check are stubbed."""

    @pytest.fixture
    def run_single(self, monkeypatch):
        import edisgo.opf.powermodels_opf as pmo

        monkeypatch.setattr(pmo.Topology, "find_meshes", lambda edisgo_obj: None)
        edisgo_obj = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        monkeypatch.setattr(
            edisgo_obj, "to_powermodels", lambda **kw: ({"name": "test"}, {})
        )

        def run(lines, returncode):
            monkeypatch.setattr(
                pmo.subprocess,
                "Popen",
                lambda *args, **kw: _FakeJuliaProcess(lines, returncode),
            )
            pmo._pm_optimize_single(edisgo_obj)

        return run

    @pytest.mark.skipif(
        not hasattr(signal, "SIGKILL"), reason="SIGKILL does not exist on Windows"
    )
    def test_killed_process(self, run_single):
        from edisgo.flex_opt.exceptions import OPFProcessError

        with pytest.raises(OPFProcessError, match="SIGKILL.*memory") as e:
            run_single([], -signal.SIGKILL)
        assert e.value.returncode == -signal.SIGKILL

    def test_julia_error(self, run_single):
        from edisgo.flex_opt.exceptions import OPFProcessError

        with pytest.raises(OPFProcessError, match="return code 1") as e:
            run_single(["ERROR: LoadError: ..."], 1)
        assert e.value.returncode == 1

    def test_no_result_returned(self, run_single):
        from edisgo.flex_opt.exceptions import OPFProcessError

        with pytest.raises(OPFProcessError, match="without returning"):
            run_single(["Starting convex SOC AC-OPF with Gurobi."], 0)

    def test_solver_found_no_solution(self, run_single):
        from edisgo.flex_opt.exceptions import InfeasibleModelError

        result = json.dumps(
            {"name": "test", "status": "NUMERICAL_ERROR", "solver": "Gurobi"}
        )
        with pytest.raises(InfeasibleModelError, match="NUMERICAL_ERROR") as e:
            run_single([result], 0)
        assert e.value.status == "NUMERICAL_ERROR"

    @pytest.mark.parametrize(
        "returncode, expected",
        [
            (-signal.SIGTERM, "killed by SIGTERM"),
            (-200, "killed by signal 200"),
            (2, "return code 2"),
        ],
    )
    def test_exit_message(self, returncode, expected):
        from edisgo.opf.powermodels_opf import _julia_exit_message

        msg = _julia_exit_message(returncode)
        assert expected in msg
        assert "memory" not in msg


class TestHeatStorageStandingLoss:
    """
    The standing loss of a thermal storage has to scale with the time step.

    ``p_loss`` is a loss per DAY (``powermodels_io._build_heat_storage``: 4 % of
    SOC per day for individual heating), so the decay between two time steps is
    ``(1 - p_loss) ** (time_elapsed / 24)``. The exponent used to be a fixed
    ``1/24``, which is only correct at hourly resolution (openego/eDisGo#697).

    The test runs the OPF on a 15-minute index and checks the energy balance the
    solver enforced, which is possible because both variables of the constraint
    are written back: ``heat_storage_t.e`` is ``hse`` and ``heat_storage_t.p`` is
    ``phs``. It also asserts that the fixed exponent does NOT satisfy the same
    balance, so the test fails if the old formula comes back.
    """

    @classmethod
    def setup_class(cls):
        cls.edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        cls.edisgo.set_time_series_worst_case_analysis()
        cls.hp = "Heat_Pump_standing_loss"
        cls.edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector="individual_heating",
            load_id=1,
            ts_active_power=pd.Series(
                index=cls.edisgo.timeseries.timeindex, data=[0.5, 0.5, 0.5, 0.5]
            ),
            ts_reactive_power="default",
            bus=cls.edisgo.topology.buses_df.index[27],
            p_set=3,
        )
        hp_name = cls.edisgo.topology.loads_df[
            cls.edisgo.topology.loads_df.type == "heat_pump"
        ].index[-1]
        cls.hp = hp_name
        cls.edisgo.heat_pump.cop_df = pd.DataFrame(
            data={hp_name: [5.0, 6.0, 5.0, 6.0]},
            index=cls.edisgo.timeseries.timeindex,
        )
        cls.edisgo.heat_pump.heat_demand_df = pd.DataFrame(
            data={hp_name: [1.0, 2.0, 2.0, 1.0]},
            index=cls.edisgo.timeseries.timeindex,
        )
        cls.edisgo.heat_pump.thermal_storage_units_df = pd.DataFrame(
            data={"capacity": [8.0], "efficiency": [1.0]}, index=[hp_name]
        )
        cls.edisgo.apply_heat_pump_operating_strategy()
        # 15-minute steps, so time_elapsed is 0.25 and the daily loss rate has to
        # be raised to 0.25/24 instead of 1/24
        cls.edisgo.resample_timeseries(freq="15min")

    @pytest.mark.runonlinux
    def test_standing_loss_uses_the_elapsed_time(self):
        time_elapsed = (
            self.edisgo.timeseries.timeindex[1] - self.edisgo.timeseries.timeindex[0]
        ).total_seconds() / 3600
        assert time_elapsed == pytest.approx(0.25)

        pm_optimize(
            self.edisgo,
            opf_version=2,
            silence_moi=True,
            method="nc",
            flexible_hps=np.array([self.hp]),
        )
        assert self.edisgo.opf_results.status in ("LOCALLY_SOLVED", "OPTIMAL")

        e = self.edisgo.opf_results.heat_storage_t.e[self.hp]
        p = self.edisgo.opf_results.heat_storage_t.p[self.hp]
        assert len(e) == len(self.edisgo.timeseries.timeindex)
        # the storage has to be charged for the decay to be observable at all;
        # on an empty storage both exponents give the same (zero) result
        assert e.max() > 0.1

        p_loss = 0.04
        decay = (1 - p_loss) ** (time_elapsed / 24)
        decay_fixed = (1 - p_loss) ** (1 / 24)  # the exponent before #697

        expected = e.values[:-1] * decay - time_elapsed * p.values[1:]
        assert np.allclose(e.values[1:], expected, atol=1e-6)

        # the balance must NOT hold with the fixed exponent, otherwise this test
        # would pass against the old formula as well
        wrong = e.values[:-1] * decay_fixed - time_elapsed * p.values[1:]
        assert not np.allclose(e.values[1:], wrong, atol=1e-6)
