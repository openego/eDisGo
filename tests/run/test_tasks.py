"""
Unit tests for individual pipeline tasks in :mod:`edisgo.run.tasks`.

These cover the task control flow without a database or SSH tunnel: a
small self-constructed ding0 grid is enough, and the DB-free branches
of ``import_overlying_grid_data`` are exercised directly.
"""

import glob
import logging
import os

import numpy as np
import pandas as pd
import pytest

import edisgo.run as edisgo_run

from edisgo.edisgo import EDisGo
from edisgo.io import electromobility_import
from edisgo.run.config import load_config
from edisgo.run.context import RunContext
from edisgo.run.tasks import flex as flex_tasks
from edisgo.run.tasks.analysis import task_optimize
from edisgo.run.tasks.flex import (
    task_aggregate_district_heating,
    task_build_flexibility_bands,
    task_import_flex,
)
from edisgo.run.tasks.io import task_import_overlying_grid_data
from edisgo.run.tasks.spatial import task_spatial_reduce, task_spatial_restore
from edisgo.run.tasks.timeseries import (
    _selection_params,
    task_manual_ts,
    task_oedb_ts,
    task_select_critical_timesteps,
    task_set_timeindex,
)
from edisgo.run.validator import validate
from edisgo.tools.temporal_complexity_reduction import (
    intervals_overlap,
    select_two_intervals,
)


@pytest.fixture
def edisgo_obj():
    """Small ding0 grid with a 3-step time index, no DB access."""
    edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
    edisgo.set_timeindex(pd.date_range("2011-01-01", periods=3, freq="h"))
    return edisgo


class TestManualTs:
    def test_manual_ts_applies_active_power(self, edisgo_obj):
        """
        task_manual_ts must forward the ``*_active_power`` args to
        EDisGo.set_time_series_manual's real parameter names (regression: the
        task used to pass unsupported kwargs and always raised TypeError).
        """
        ti = edisgo_obj.timeseries.timeindex
        gen = edisgo_obj.topology.generators_df.index[0]
        df = pd.DataFrame({gen: [0.1, 0.2, 0.3]}, index=ti)

        ctx = RunContext()
        result = task_manual_ts(edisgo_obj, ctx, generators_active_power=df)

        assert gen in result.timeseries.generators_active_power.columns
        assert ctx.flags["timeseries_set"] is True


class TestImportFlex:
    """import_flex reads the flexibilities: list and dispatches per carrier."""

    def _fake_carrier_tasks(self, monkeypatch):
        calls = []

        def make_fake(carrier):
            def fake(edisgo, ctx, **kwargs):
                calls.append((carrier, kwargs))
                return edisgo

            return fake

        for carrier in flex_tasks.FLEX_CARRIERS:
            monkeypatch.setitem(flex_tasks._CARRIER_TASKS, carrier, make_fake(carrier))
        return calls

    def test_imports_configured_carriers(self, monkeypatch):
        calls = self._fake_carrier_tasks(monkeypatch)
        ctx = RunContext(raw_config={"flexibilities": ["dsm", "heat_pumps"]})
        sentinel = object()
        assert task_import_flex(sentinel, ctx) is sentinel
        # dispatched in FLEX_CARRIERS order, regardless of list order
        assert [c for c, _ in calls] == ["heat_pumps", "dsm"]

    def test_carrier_kwargs_forwarded(self, monkeypatch):
        calls = self._fake_carrier_tasks(monkeypatch)
        ctx = RunContext(raw_config={"flexibilities": ["electromobility"]})
        task_import_flex(object(), ctx, electromobility={"charging_strategy": None})
        assert calls == [("electromobility", {"charging_strategy": None})]

    def test_carriers_param_overrides_config(self, monkeypatch):
        calls = self._fake_carrier_tasks(monkeypatch)
        ctx = RunContext(raw_config={"flexibilities": ["dsm"]})
        task_import_flex(object(), ctx, carriers=["home_batteries"])
        assert [c for c, _ in calls] == ["home_batteries"]

    def test_no_carriers_raises(self):
        with pytest.raises(ValueError, match="nothing to import"):
            task_import_flex(object(), RunContext(raw_config={}))

    def test_unknown_carrier_raises(self):
        ctx = RunContext(raw_config={"flexibilities": ["fusion_reactors"]})
        with pytest.raises(ValueError, match="Unknown flexibilities"):
            task_import_flex(object(), ctx)


class TestBuildFlexibilityBands:
    def test_build_flexibility_bands_scopes_to_timeindex(self):
        """
        task_build_flexibility_bands produces bands matching
        edisgo.timeseries.timeindex exactly, also for a time index shorter than
        SimBEV's simulated range and set in another year than the reference year.
        """
        edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_2_path)
        electromobility_import.import_electromobility_from_dir(
            edisgo,
            pytest.simbev_example_scenario_path,
            pytest.tracbev_example_scenario_path,
        )
        electromobility_import.distribute_charging_demand(edisgo)
        electromobility_import.integrate_charging_parks(edisgo)

        edisgo.set_timeindex(pd.date_range("2035-01-15", periods=24, freq="h"))
        short_timeindex = pd.date_range("2011-01-15", periods=24, freq="h")

        ctx = RunContext(flags={"has_electromobility": True})
        result = task_build_flexibility_bands(edisgo, ctx)

        for key in ("upper_power", "lower_energy", "upper_energy"):
            pd.testing.assert_index_equal(
                result.electromobility.flexibility_bands[key].index,
                short_timeindex,
            )


class TestImportOverlyingGridData:
    def _ctx(self, og_cfg, overlying_grid_data=None):
        return RunContext(
            raw_config={"overlying_grid": og_cfg},
            overlying_grid_data=overlying_grid_data,
        )

    def test_disabled_returns_unchanged(self):
        """enabled: false short-circuits before the grid is even touched."""
        sentinel = object()
        ctx = self._ctx({"enabled": False})
        assert task_import_overlying_grid_data(sentinel, ctx) is sentinel

    def test_unknown_source_warns(self, edisgo_obj, caplog):
        ctx = self._ctx({"enabled": True, "source": "bogus"})
        result = task_import_overlying_grid_data(edisgo_obj, ctx)
        assert result is edisgo_obj
        assert "unknown source" in caplog.text

    def test_etrago_without_data_warns(self, edisgo_obj, caplog):
        ctx = self._ctx({"enabled": True, "source": "etrago"}, overlying_grid_data=None)
        result = task_import_overlying_grid_data(edisgo_obj, ctx)
        assert result is edisgo_obj
        assert "no" in caplog.text.lower()

    def test_etrago_empty_data_does_not_crash(self, edisgo_obj):
        """
        A partial/empty etrago dict must not raise (regression: the task used
        to call .empty on dict.get() results that were None).
        """
        ctx = self._ctx({"enabled": True, "source": "etrago"}, overlying_grid_data={})
        # must simply return without AttributeError
        assert task_import_overlying_grid_data(edisgo_obj, ctx) is edisgo_obj

    def test_etrago_dispatchable_ts_aligned_to_timeindex(self):
        """
        The dispatchable generator time series from eTraGo are aligned to the
        EDisGo time index like all other overlying-grid data, so that the
        dispatchable generators get time series without NaN.
        """
        edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        edisgo.set_timeindex(pd.date_range("2035-01-15", periods=3, freq="h"))
        timeindex = pd.date_range("2011-01-15", periods=3, freq="h")
        etrago_index = pd.date_range("2011-01-01", periods=8760, freq="h")
        disp_ts = pd.DataFrame({"gas": 0.5}, index=etrago_index)
        ctx = self._ctx(
            {"enabled": True, "source": "etrago"},
            overlying_grid_data={"dispatchable_generators_active_power": disp_ts},
        )

        task_import_overlying_grid_data(edisgo, ctx)

        gens = edisgo.topology.generators_df
        gas_gens = gens.index[gens.type == "gas"]
        ts = edisgo.timeseries.generators_active_power.loc[:, gas_gens]
        pd.testing.assert_index_equal(ts.index, timeindex)
        assert not ts.isna().any().any()
        expected = 0.5 * gens.loc[gas_gens, "p_nom"]
        pd.testing.assert_series_equal(ts.iloc[0], expected, check_names=False)

    def test_csv_without_path_warns(self, edisgo_obj, caplog):
        ctx = self._ctx({"enabled": True, "source": "csv"})
        result = task_import_overlying_grid_data(edisgo_obj, ctx)
        assert result is edisgo_obj
        assert "path" in caplog.text.lower()

    def test_etrago_dispatchable_generators_ts_is_aligned(self, edisgo_obj, caplog):
        """
        dispatchable_generators_active_power and renewables_potential from
        eTraGo are both aligned to edisgo.timeseries.timeindex by
        OverlyingGrid.from_etrago before the task applies them, so the
        resulting active power series are not empty.
        """
        disp_ts = pd.DataFrame(
            {"other": [1.0, 1.0, 1.0]},
            index=pd.date_range("2035-01-01", periods=3, freq="h"),
        )
        ctx = self._ctx(
            {"enabled": True, "source": "etrago"},
            overlying_grid_data={"dispatchable_generators_active_power": disp_ts},
        )

        with caplog.at_level("WARNING"):
            result = task_import_overlying_grid_data(edisgo_obj, ctx)

        assert "2035" in caplog.text
        assert not result.timeseries.generators_active_power.empty
        pd.testing.assert_index_equal(
            result.timeseries.generators_active_power.index,
            edisgo_obj.timeseries.timeindex,
        )

    def test_etrago_max_hours(self, edisgo_obj):
        """
        eTraGo gives the battery state of charge in p.u. of its own storage
        capacity, so the storage units take over eTraGo's max_hours.
        """
        assert not (edisgo_obj.topology.storage_units_df.max_hours == 2.0).any()
        ctx = self._ctx(
            {"enabled": True, "source": "etrago"},
            overlying_grid_data={"storage_units_max_hours": 2.0},
        )
        task_import_overlying_grid_data(edisgo_obj, ctx)
        assert (edisgo_obj.topology.storage_units_df.max_hours == 2.0).all()

    def test_csv_max_hours(self, edisgo_obj, tmp_path):
        """storage_units_max_hours.csv holds the single value as eGo exports it."""
        pd.Series({"storage_units_max_hours": 2.0}, name="value").to_csv(
            tmp_path / "storage_units_max_hours.csv", header=True
        )
        ctx = self._ctx({"enabled": True, "source": "csv", "path": str(tmp_path)})
        task_import_overlying_grid_data(edisgo_obj, ctx)
        assert (edisgo_obj.topology.storage_units_df.max_hours == 2.0).all()

    def test_csv_renewables_potential_with_one_carrier(self, edisgo_obj, tmp_path):
        """
        A renewables_potential.csv with a single carrier is read as a DataFrame
        and sets the time series of the generators of that carrier.
        """
        timeindex = edisgo_obj.timeseries.timeindex
        pd.DataFrame({"solar": [0.1, 0.2, 0.3]}, index=timeindex).to_csv(
            tmp_path / "renewables_potential.csv"
        )
        ctx = self._ctx({"enabled": True, "source": "csv", "path": str(tmp_path)})
        task_import_overlying_grid_data(edisgo_obj, ctx)

        gens = edisgo_obj.topology.generators_df
        solar = gens.index[gens.type == "solar"]
        assert len(solar) > 0
        ts = edisgo_obj.timeseries.generators_active_power.loc[timeindex, solar]
        expected = np.outer([0.1, 0.2, 0.3], gens.loc[solar, "p_nom"])
        np.testing.assert_allclose(ts.values, expected)

    @staticmethod
    def _add_dispatchable_generators(edisgo):
        """
        Adds generators of the types the eGon generator import gives, at 0.7 p.u.
        as after task oedb_ts with ``dispatchable: {other: 0.7}``. CHP plants
        have a thermal capacity.
        """
        timeindex = edisgo.timeseries.timeindex
        names = {}
        for gen_type, p_nom_th in (
            ("gas extended", 1.2),
            ("biomass", 0.6),
            ("biomass", None),
            ("water", None),
            ("reservoir", None),
            ("hydrogen", None),
        ):
            name = edisgo.add_component(
                comp_type="generator",
                ts_active_power=pd.Series(0.7 * 0.5, index=timeindex),
                ts_reactive_power="default",
                bus=edisgo.topology.buses_df.index[28],
                p_nom=0.5,
                generator_type=gen_type,
                p_nom_th=p_nom_th,
            )
            chp = "CHP" if p_nom_th else "no CHP"
            names[f"{gen_type}, {chp}"] = name
        return names

    @pytest.mark.parametrize("source", ["etrago", "csv"])
    def test_dispatchable_generators_follow_their_etrago_carrier(
        self, edisgo_obj, tmp_path, source
    ):
        """
        eGo hands over the dispatch per eTraGo carrier. Each generator follows the
        carrier eGo merges its eTraGo generators into: CHP plants gas_CHP or
        biomass_CHP, hydro plants run_of_river. The gas plant without heat of the
        test grid follows gas.
        """
        names = self._add_dispatchable_generators(edisgo_obj)
        timeindex = edisgo_obj.timeseries.timeindex
        dispatch = pd.DataFrame(
            {
                "gas": [0.1, 0.2, 0.3],
                "gas_CHP": [0.2, 0.3, 0.4],
                "biomass_CHP": [0.3, 0.4, 0.5],
                "biomass": [0.4, 0.5, 0.6],
                "run_of_river": [0.5, 0.6, 0.7],
            },
            index=timeindex,
        )
        if source == "csv":
            dispatch.to_csv(tmp_path / "dispatchable_generators_active_power.csv")
            ctx = self._ctx({"enabled": True, "source": "csv", "path": str(tmp_path)})
        else:
            ctx = self._ctx(
                {"enabled": True, "source": "etrago"},
                overlying_grid_data={"dispatchable_generators_active_power": dispatch},
            )

        task_import_overlying_grid_data(edisgo_obj, ctx)

        gens = edisgo_obj.topology.generators_df
        ts = edisgo_obj.timeseries.generators_active_power
        gas = gens.index[gens.type == "gas"][0]
        for name, carrier in (
            (gas, "gas"),
            (names["gas extended, CHP"], "gas_CHP"),
            (names["biomass, CHP"], "biomass_CHP"),
            (names["biomass, no CHP"], "biomass"),
            (names["water, no CHP"], "run_of_river"),
            (names["reservoir, no CHP"], "run_of_river"),
        ):
            np.testing.assert_allclose(
                ts.loc[timeindex, name], dispatch[carrier] * gens.at[name, "p_nom"]
            )

    def test_dispatchable_generators_without_carrier_keep_time_series(
        self, edisgo_obj, caplog
    ):
        """
        A generator whose carrier eTraGo gives no dispatch for keeps its time
        series, and a warning names the carrier. So does a carrier without
        generators in the grid.
        """
        names = self._add_dispatchable_generators(edisgo_obj)
        hydrogen = names["hydrogen, no CHP"]
        before = edisgo_obj.timeseries.generators_active_power[hydrogen].copy()
        dispatch = pd.DataFrame(
            {"run_of_river": 0.5, "oil": 0.2}, index=edisgo_obj.timeseries.timeindex
        )
        ctx = self._ctx(
            {"enabled": True, "source": "etrago"},
            overlying_grid_data={"dispatchable_generators_active_power": dispatch},
        )

        with caplog.at_level(logging.WARNING):
            task_import_overlying_grid_data(edisgo_obj, ctx)

        ts = edisgo_obj.timeseries.generators_active_power
        pd.testing.assert_series_equal(ts[hydrogen], before)
        assert "'hydrogen'" in caplog.text
        assert "'oil'" in caplog.text


def _grid_with_heat_pumps():
    """
    The district heating grid of ``_grid_with_district_heating`` plus three heat
    pumps for individual heating with 1, 2 and 3 MW.
    """
    edisgo = _grid_with_district_heating()
    for p_set, bus_i in ((1.0, 26), (2.0, 30), (3.0, 32)):
        edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector="individual_heating",
            ts_active_power=pd.Series(
                index=edisgo.timeseries.timeindex, data=[0.5, 0.5, 0.5]
            ),
            ts_reactive_power="default",
            bus=edisgo.topology.buses_df.index[bus_i],
            p_set=p_set,
        )
    return edisgo


# thermal storage of the grid in eTraGo, as eGo hands it over: 3.5 MWh for
# individual heating, 50 MWh in district heating area 130
THERMAL_STORAGE = {
    "thermal_storage_decentral_capacity": 3.5,
    "thermal_storage_decentral_efficiency": 0.84,
    "thermal_storage_central_capacity": pd.Series({130.0: 50.0}),
    "thermal_storage_central_efficiency": 0.84,
}


class TestThermalStorageFromEtrago:
    """
    eGo hands over the thermal storage capacities from eTraGo. Without them every
    heat pump has a thermal storage of 0 MWh in the OPF and cannot shift its
    operation.
    """

    def _check(self, edisgo):
        loads = edisgo.topology.loads_df
        storage = edisgo.heat_pump.thermal_storage_units_df
        # individual heating: the heat pumps in the order of their names, as long
        # as there is at least 1 MWh per MW (1 + 2 MW of 3.5 MWh, not 3 MW more),
        # the capacity split by nominal power
        individual = loads[loads.sector == "individual_heating"].p_set.sort_index()
        selected = individual.index[:2]
        pd.testing.assert_series_equal(
            storage.loc[selected, "capacity"],
            individual[selected] * 3.5 / individual[selected].sum(),
            check_names=False,
        )
        assert individual.index[2] not in storage.index
        # district heating: the whole storage of the area at its heat pump
        hp = loads.index[loads.sector == "district_heating"][0]
        rh = loads.index[loads.sector == "district_heating_resistive_heater"][0]
        assert storage.at[hp, "capacity"] == 50.0
        assert rh not in storage.index
        assert (storage.efficiency == 0.84).all()

    def test_from_etrago(self):
        edisgo = _grid_with_heat_pumps()
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}},
            overlying_grid_data=dict(THERMAL_STORAGE),
        )
        task_import_overlying_grid_data(edisgo, ctx)
        self._check(edisgo)

    def test_from_csv_as_ego_exports_it(self, tmp_path):
        """eGo writes one file per key, a single value or one per area."""
        for key, value in THERMAL_STORAGE.items():
            path = tmp_path / f"{key}.csv"
            if isinstance(value, pd.Series):
                value.rename("e_nom_opt").rename_axis("bus0").to_csv(path)
            else:
                pd.Series({key: value}, name="value").to_csv(path, header=True)
        edisgo = _grid_with_heat_pumps()
        ctx = RunContext(
            raw_config={
                "overlying_grid": {
                    "enabled": True,
                    "source": "csv",
                    "path": str(tmp_path),
                }
            },
        )
        task_import_overlying_grid_data(edisgo, ctx)
        self._check(edisgo)

    def test_storage_stays_with_the_merged_district_heating_unit(self):
        """
        The aggregation merges the resistive heater into the heat pump that holds
        the storage, and the remaining heat demand may become negative where the
        storage takes up heat from other sources.
        """
        edisgo = _grid_with_heat_pumps()
        edisgo.overlying_grid.feedin_district_heating = pd.DataFrame(
            {"130": [1.0, 8.0, 1.0]}, index=edisgo.timeseries.timeindex
        )
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}},
            overlying_grid_data=dict(THERMAL_STORAGE),
        )
        task_import_overlying_grid_data(edisgo, ctx)
        task_aggregate_district_heating(edisgo, RunContext())

        hp = edisgo.topology.loads_df.index[
            edisgo.topology.loads_df.sector == "district_heating"
        ][0]
        assert edisgo.heat_pump.thermal_storage_units_df.at[hp, "capacity"] == 50.0
        # 6 MW heat demand against 8 MW from other sources
        t = edisgo.timeseries.timeindex[1]
        assert edisgo.heat_pump.heat_demand_df.at[t, hp] == -2.0
        assert edisgo.timeseries.loads_active_power.at[t, hp] == 0.0

    def test_no_capacity_warns(self, caplog):
        edisgo = _grid_with_heat_pumps()
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}},
            overlying_grid_data={},
        )
        with caplog.at_level(logging.WARNING):
            task_import_overlying_grid_data(edisgo, ctx)
        assert edisgo.heat_pump.thermal_storage_units_df.empty
        assert "no thermal storage capacity" in caplog.text


def _grid_with_district_heating():
    """
    Small grid with one district heating area holding a heat pump and a
    resistive heater, plus the heat-pump data the aggregation needs.
    """
    edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
    edisgo.set_timeindex(pd.date_range("2011-01-01", periods=3, freq="h"))
    for sector, p_set, bus_i in (
        ("district_heating", 3, 27),
        ("district_heating_resistive_heater", 2, 27),
    ):
        edisgo.add_component(
            comp_type="load",
            type="heat_pump",
            sector=sector,
            district_heating_id=130,
            ts_active_power=pd.Series(
                index=edisgo.timeseries.timeindex, data=[1.0, 1.0, 1.0]
            ),
            ts_reactive_power="default",
            bus=edisgo.topology.buses_df.index[bus_i],
            p_set=p_set,
        )
    hps = edisgo.topology.loads_df.index[edisgo.topology.loads_df.type == "heat_pump"]
    ti = edisgo.timeseries.timeindex
    edisgo.heat_pump.cop_df = pd.DataFrame(
        {hp: [3.0, 3.0, 3.0] for hp in hps}, index=ti
    )
    edisgo.heat_pump.heat_demand_df = pd.DataFrame(
        {hp: [6.0, 6.0, 6.0] for hp in hps}, index=ti
    )
    return edisgo


class TestAggregateDistrictHeating:
    """
    openego/eGo#202: ``overlying_grid.feedin_district_heating`` had no consumer
    in the runner path, so other heat sources were never subtracted from the
    district heating demand and the PtH units were never merged.
    """

    def test_no_district_heating_is_a_noop(self, edisgo_obj, caplog):
        ctx = RunContext()
        n_before = len(edisgo_obj.topology.loads_df)
        with caplog.at_level(logging.INFO, logger="edisgo.run"):
            assert task_aggregate_district_heating(edisgo_obj, ctx) is edisgo_obj
        assert len(edisgo_obj.topology.loads_df) == n_before
        assert "no district heating" in caplog.text

    def test_units_are_merged(self):
        edisgo = _grid_with_district_heating()
        rh = edisgo.topology.loads_df.index[
            edisgo.topology.loads_df.sector == "district_heating_resistive_heater"
        ][0]
        task_aggregate_district_heating(edisgo, RunContext())
        # the resistive heater is merged into the heat pump and removed
        assert rh not in edisgo.topology.loads_df.index
        assert rh not in edisgo.heat_pump.heat_demand_df.columns
        hp = edisgo.topology.loads_df.index[
            edisgo.topology.loads_df.sector == "district_heating"
        ][0]
        assert edisgo.topology.loads_df.at[hp, "p_set"] == 5

    def test_feedin_is_subtracted_from_the_heat_demand(self):
        edisgo = _grid_with_district_heating()
        hp = edisgo.topology.loads_df.index[
            edisgo.topology.loads_df.sector == "district_heating"
        ][0]
        demand_before = edisgo.heat_pump.heat_demand_df[hp].copy()
        edisgo.overlying_grid.feedin_district_heating = pd.DataFrame(
            {"130": [1.5, 1.5, 1.5]}, index=edisgo.timeseries.timeindex
        )
        task_aggregate_district_heating(edisgo, RunContext())
        pd.testing.assert_series_equal(
            edisgo.heat_pump.heat_demand_df[hp],
            demand_before - 1.5,
            check_names=False,
        )

    def test_float_district_heating_ids_are_normalised_on_import(self):
        """
        eTraGo delivers the district heating ID as a float, but both consumers
        look it up as the string of an integer. The import task normalises the
        column labels so the feed-in is not silently missed.
        """
        edisgo = _grid_with_district_heating()
        edisgo.overlying_grid.feedin_district_heating = pd.DataFrame(
            {130.0: [1.5, 1.5, 1.5]}, index=edisgo.timeseries.timeindex
        )
        edisgo.overlying_grid.thermal_storage_units_central_soc = pd.DataFrame(
            {"130.0": [0.5, 0.5, 0.5]}, index=edisgo.timeseries.timeindex
        )
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}},
            overlying_grid_data={},
        )
        task_import_overlying_grid_data(edisgo, ctx)
        assert list(edisgo.overlying_grid.feedin_district_heating.columns) == ["130"]
        assert list(
            edisgo.overlying_grid.thermal_storage_units_central_soc.columns
        ) == ["130"]

        # and with the labels normalised the feed-in actually lands
        hp = edisgo.topology.loads_df.index[
            edisgo.topology.loads_df.sector == "district_heating"
        ][0]
        demand_before = edisgo.heat_pump.heat_demand_df[hp].copy()
        task_aggregate_district_heating(edisgo, RunContext())
        assert (edisgo.heat_pump.heat_demand_df[hp] < demand_before).all()

    def test_validator_enforces_the_order_against_the_overlying_grid_import(self):
        """
        Putting the task before ``import_overlying_grid_data`` used to pass
        validation and then silently take the "no feed-in" branch -- i.e.
        reintroduce openego/eGo#202 without any error. The task declares
        ``requires={"overlying_grid"}`` so the validator catches it.
        """
        from edisgo.run.validator import validate

        bad_orders = [
            # aggregation before the import
            [
                "setup_grid",
                "worst_case_ts",
                "aggregate_district_heating",
                "import_overlying_grid_data",
                "reactive_power",
            ],
            # no import at all
            [
                "setup_grid",
                "worst_case_ts",
                "aggregate_district_heating",
                "reactive_power",
            ],
        ]
        for pipeline in bad_orders:
            with pytest.raises(ValueError, match="requires 'overlying_grid'"):
                validate({"pipeline": pipeline})

        # the correct order validates
        validate(
            {
                "pipeline": [
                    "setup_grid",
                    "worst_case_ts",
                    "import_overlying_grid_data",
                    "aggregate_district_heating",
                    "reactive_power",
                ]
            }
        )

    def test_load_from_base_satisfies_the_overlying_grid_requirement(self):
        """
        ``load_from_base(import_overlying_grid=True)`` restores the overlying
        grid from a saved directory, so a pipeline that continues with the
        aggregation has the data. Declaring only ``provides={"grid"}`` made the
        validator reject that pipeline.
        """
        from edisgo.run.validator import validate

        validate(
            {
                "pipeline": [
                    {"load_from_base": {"import_overlying_grid": True}},
                    "aggregate_district_heating",
                    "reactive_power",
                ]
            }
        )

    def test_validator_enforces_the_order_against_reactive_power(self):
        """
        The task drops the resistive heater's power series and re-applies the
        heat-pump operating strategy, which writes active power and zeroes
        reactive power. Running it after ``reactive_power`` would leave the
        merged component's reactive power stale, so ``ts_altering=True``
        makes the validator reject that order.
        """
        from edisgo.run.validator import validate

        with pytest.raises(ValueError, match="reactive_power"):
            validate(
                {
                    "pipeline": [
                        "setup_grid",
                        "worst_case_ts",
                        "import_overlying_grid_data",
                        "reactive_power",
                        "aggregate_district_heating",
                    ]
                }
            )

    def test_one_unreadable_label_does_not_block_the_others(self, caplog):
        """
        A geo-join miss in eGo produces a single NaN column label. Normalising
        per frame let that one label leave every other label a float, which
        then silently missed downstream.
        """
        import logging

        edisgo = _grid_with_district_heating()
        edisgo.overlying_grid.feedin_district_heating = pd.DataFrame(
            {130.0: [1.0, 1.0, 1.0], float("nan"): [0.0, 0.0, 0.0]},
            index=edisgo.timeseries.timeindex,
        )
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}}
        )
        ctx.overlying_grid_data = {
            "feedin_district_heating": edisgo.overlying_grid.feedin_district_heating
        }
        with caplog.at_level(logging.WARNING, logger="edisgo.run"):
            task_import_overlying_grid_data(edisgo, ctx)

        cols = list(edisgo.overlying_grid.feedin_district_heating.columns)
        assert "130" in cols, cols
        assert "Could not read" in caplog.text

    def test_labels_collapsing_to_duplicates_are_left_alone(self, caplog):
        """
        130.0 next to "130" normalises to two identical labels, which makes the
        downstream lookups return a DataFrame where a Series is expected.
        """
        import logging

        edisgo = _grid_with_district_heating()
        frame = pd.DataFrame(
            {130.0: [1.0, 1.0, 1.0], "130": [2.0, 2.0, 2.0]},
            index=edisgo.timeseries.timeindex,
        )
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}}
        )
        ctx.overlying_grid_data = {"feedin_district_heating": frame}
        with caplog.at_level(logging.WARNING, logger="edisgo.run"):
            task_import_overlying_grid_data(edisgo, ctx)

        assert list(edisgo.overlying_grid.feedin_district_heating.columns) == [
            130.0,
            "130",
        ]
        assert "would produce duplicates" in caplog.text

    def test_infinite_label_does_not_kill_the_run(self, caplog):
        """``inf`` raises OverflowError, which is not a TypeError or ValueError."""
        import logging

        edisgo = _grid_with_district_heating()
        frame = pd.DataFrame(
            {130.0: [1.0, 1.0, 1.0], float("inf"): [0.0, 0.0, 0.0]},
            index=edisgo.timeseries.timeindex,
        )
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}}
        )
        ctx.overlying_grid_data = {"feedin_district_heating": frame}
        with caplog.at_level(logging.WARNING, logger="edisgo.run"):
            task_import_overlying_grid_data(edisgo, ctx)

        assert "130" in list(edisgo.overlying_grid.feedin_district_heating.columns)

    def test_non_numeric_columns_warn_and_are_kept(self, caplog):
        edisgo = _grid_with_district_heating()
        edisgo.overlying_grid.feedin_district_heating = pd.DataFrame(
            {"grid1": [1.5, 1.5, 1.5]}, index=edisgo.timeseries.timeindex
        )
        ctx = RunContext(
            raw_config={"overlying_grid": {"enabled": True, "source": "etrago"}},
            overlying_grid_data={},
        )
        task_import_overlying_grid_data(edisgo, ctx)
        assert list(edisgo.overlying_grid.feedin_district_heating.columns) == ["grid1"]
        assert "district heating IDs" in caplog.text


class TestIntervalSelectionHelpers:
    """Pure helpers for auto interval selection — no DB, no power flow."""

    @staticmethod
    def _week(start):
        return pd.date_range(start=start, periods=168, freq="h")

    def test_overlap_detection(self):
        a = self._week("2035-01-01")
        assert intervals_overlap(a, self._week("2035-01-04"))  # overlaps
        assert not intervals_overlap(a, self._week("2035-06-01"))  # disjoint

    def test_disjoint_top_intervals_kept_as_two(self):
        load = [self._week("2035-01-01")]
        volt = [self._week("2035-06-01")]
        result = select_two_intervals(load, volt)
        assert len(result) == 2
        assert not intervals_overlap(result[0], result[1])

    def test_overlap_falls_to_next_ranked_voltage(self):
        load = [self._week("2035-01-01")]
        # first voltage candidate overlaps the top loading interval, second does not
        volt = [self._week("2035-01-03"), self._week("2035-09-01")]
        result = select_two_intervals(load, volt)
        assert len(result) == 2
        assert result[1].equals(volt[1])

    def test_all_overlap_concatenates_to_one(self):
        load = [self._week("2035-01-01")]
        volt = [self._week("2035-01-03")]  # only candidate, overlaps
        result = select_two_intervals(load, volt)
        assert len(result) == 1
        merged = result[0]
        # merged interval is contiguous and spans both inputs
        assert merged.min() == load[0].min()
        assert merged.max() == volt[0].max()
        assert (merged[1:] - merged[:-1]).nunique() == 1  # regular spacing

    def test_single_side_only(self):
        week = self._week("2035-01-01")
        for result in (
            select_two_intervals([week], []),
            select_two_intervals([], [week]),
        ):
            assert len(result) == 1
            assert result[0].equals(week)
        assert select_two_intervals([], []) == []


class TestSetTimeindex:
    def test_explicit_timestamps_on_empty_index(self, edisgo_obj):
        """
        With no time index set yet (early pipeline position), set_timeindex
        sets the index and stashes it for the data imports.
        """
        edisgo_obj.set_timeindex(pd.DatetimeIndex([]))
        ts = ["2011-01-01 00:00", "2011-01-01 02:00"]
        ctx = RunContext()
        result = task_set_timeindex(edisgo_obj, ctx, timestamps=ts)
        assert list(result.timeseries.timeindex) == list(pd.to_datetime(ts))
        assert list(ctx.flags["selected_timeindex"]) == list(pd.to_datetime(ts))

    def test_range_reduces_existing_timeseries(self, edisgo_obj):
        """A start/periods range with an existing 3-step index reduces to it."""
        ctx = RunContext()
        result = task_set_timeindex(
            edisgo_obj, ctx, start="2011-01-01 00:00", periods=2
        )
        assert len(result.timeseries.timeindex) == 2

    def test_ranges_select_separate_weeks(self, edisgo_obj):
        """Two ranges, one with periods and one with end, give one index with
        the gap between them kept."""
        edisgo_obj.set_timeindex(pd.DatetimeIndex([]))
        ctx = RunContext()
        task_set_timeindex(
            edisgo_obj,
            ctx,
            ranges=[
                {"start": "2011-07-03 00:00", "end": "2011-07-09 23:00"},
                {"start": "2011-01-09 00:00", "periods": 168},
            ],
        )
        expected = pd.date_range("2011-01-09", periods=168, freq="h").append(
            pd.date_range("2011-07-03", periods=168, freq="h")
        )
        assert edisgo_obj.timeseries.timeindex.equals(expected)
        assert ctx.flags["selected_timeindex"].equals(expected)

    def test_overlapping_ranges_without_duplicates(self, edisgo_obj):
        edisgo_obj.set_timeindex(pd.DatetimeIndex([]))
        task_set_timeindex(
            edisgo_obj,
            RunContext(),
            ranges=[
                {"start": "2011-01-01 00:00", "periods": 3},
                {"start": "2011-01-01 01:00", "periods": 3},
            ],
        )
        assert edisgo_obj.timeseries.timeindex.equals(
            pd.date_range("2011-01-01", periods=4, freq="h")
        )

    def test_ranges_shifted_to_timeseries_year(self, edisgo_obj):
        """Ranges written in the scenario year reduce an existing time series
        of another year, with the gap between them kept."""
        edisgo_obj.set_timeindex(pd.date_range("2011-01-01", periods=48, freq="h"))
        task_set_timeindex(
            edisgo_obj,
            RunContext(),
            ranges=[
                {"start": "2035-01-01 00:00", "periods": 2},
                {"start": "2035-01-02 00:00", "periods": 2},
            ],
        )
        assert list(edisgo_obj.timeseries.timeindex) == list(
            pd.to_datetime(
                [
                    "2011-01-01 00:00",
                    "2011-01-01 01:00",
                    "2011-01-02 00:00",
                    "2011-01-02 01:00",
                ]
            )
        )

    def test_missing_args_raises(self, edisgo_obj):
        with pytest.raises(ValueError, match="timestamps.*start"):
            task_set_timeindex(edisgo_obj, RunContext())

    def test_shifts_user_timestamps_to_timeseries_year(self, edisgo_obj):
        """
        Reducing an existing (differently-yeared) time series shifts the user
        timestamps to the time-series year so slicing matches.
        """
        # existing time series in 2011
        edisgo_obj.set_timeindex(pd.date_range("2011-06-01", periods=5, freq="h"))
        # user selects timestamps written in the scenario year 2035
        ctx = RunContext()
        task_set_timeindex(
            edisgo_obj, ctx, timestamps=["2035-06-01 01:00", "2035-06-01 03:00"]
        )
        assert list(edisgo_obj.timeseries.timeindex) == [
            pd.Timestamp("2011-06-01 01:00"),
            pd.Timestamp("2011-06-01 03:00"),
        ]


class TestOedbTs:
    """
    fluctuating/conventional_loads are disabled below to keep these tests
    DB-free, in line with this module's convention (see module docstring).
    Only the scenario validation and time-index resolution are exercised;
    the actual oedb import is covered separately in
    tests/io/test_timeseries_import.py.
    """

    def test_reference_year_independent_of_scenario(self, edisgo_obj):
        # without timeindex, the time index is set to the reference year for
        # every scenario
        edisgo_obj.set_timeindex(pd.DatetimeIndex([]))
        ctx = RunContext(scenario="eGon100RE")
        result = task_oedb_ts(
            edisgo_obj, ctx, fluctuating=None, conventional_loads=None
        )
        assert not result.timeseries.timeindex.empty
        assert result.timeseries.timeindex[0].year == 2011

    def test_without_scenario(self, edisgo_obj):
        # no scenario is needed if no data is loaded from the oedb
        edisgo_obj.set_timeindex(pd.DatetimeIndex([]))
        result = task_oedb_ts(
            edisgo_obj, RunContext(), fluctuating=None, conventional_loads=None
        )
        assert result.timeseries.timeindex[0].year == 2011


class TestSelectCriticalTimesteps:
    def test_without_active_power_raises(self, edisgo_obj):
        with pytest.raises(ValueError, match="active-power time series"):
            task_select_critical_timesteps(edisgo_obj, RunContext())

    def test_unknown_method_raises(self, edisgo_obj):
        ctx = RunContext()
        ctx.flags["timeseries_set"] = True
        with pytest.raises(ValueError, match="power_flow.*residual_load"):
            task_select_critical_timesteps(edisgo_obj, ctx, method="bogus")

    def test_residual_load_requires_overlying_grid(self, edisgo_obj):
        """residual_load method must raise when no overlying-grid data is set."""
        ctx = RunContext()
        ctx.flags["timeseries_set"] = True
        with pytest.raises(ValueError, match="overlying-grid data"):
            task_select_critical_timesteps(edisgo_obj, ctx, method="residual_load")


class TestTimestepSelectionBlock:
    """The top-level timestep_selection block picks and configures the
    time-step selection task (its checks are tested in test_validator.py).
    The edisgo_obj fixture has 3 time steps, so an unchanged length means the
    task was skipped."""

    def _ctx(self, selection):
        ctx = RunContext(raw_config={"timestep_selection": selection})
        # select_critical_timesteps requires active-power time series
        ctx.flags["timeseries_set"] = True
        return ctx

    def test_picked_set_timeindex_runs_with_block_params(self, edisgo_obj):
        ctx = self._ctx(
            {
                "task": "set_timeindex",
                "set_timeindex": {"start": "2011-01-01 00:00", "periods": 2},
            }
        )
        task_set_timeindex(edisgo_obj, ctx)
        assert len(edisgo_obj.timeseries.timeindex) == 2

    def test_other_task_is_skipped(self, edisgo_obj):
        # would raise for the unknown method if it ran
        ctx = self._ctx(
            {
                "task": "set_timeindex",
                "select_critical_timesteps": {"method": "bogus"},
            }
        )
        assert task_select_critical_timesteps(edisgo_obj, ctx) is edisgo_obj
        assert len(edisgo_obj.timeseries.timeindex) == 3

    def test_picked_select_critical_timesteps_runs_with_block_params(self, edisgo_obj):
        ctx = self._ctx(
            {
                "task": "select_critical_timesteps",
                "select_critical_timesteps": {"method": "bogus"},
            }
        )
        with pytest.raises(ValueError, match="got 'bogus'"):
            task_select_critical_timesteps(edisgo_obj, ctx)

    def test_task_none_skips_both(self, edisgo_obj):
        ctx = self._ctx({"task": "none"})
        task_set_timeindex(edisgo_obj, ctx)
        task_select_critical_timesteps(edisgo_obj, ctx)
        assert len(edisgo_obj.timeseries.timeindex) == 3

    def test_null_block_uses_inline_params(self, edisgo_obj):
        task_set_timeindex(
            edisgo_obj, self._ctx(None), start="2011-01-01 00:00", periods=2
        )
        assert len(edisgo_obj.timeseries.timeindex) == 2

    def test_extending_config_switches_task_without_mixing_params(self):
        """Switching spatial_reduction_opf (set_timeindex) to
        select_critical_timesteps must not pass the preset's set_timeindex
        parameters to select_critical_timesteps."""
        cfg = load_config(
            {
                "extends": "spatial_reduction_opf",
                "timestep_selection": {
                    "task": "select_critical_timesteps",
                    "select_critical_timesteps": {"method": "power_flow"},
                },
            }
        )
        validate(cfg)
        ctx = RunContext(raw_config=cfg)
        assert _selection_params(ctx, "select_critical_timesteps", {}) == {
            "method": "power_flow"
        }
        assert _selection_params(ctx, "set_timeindex", {}) is None

    @pytest.mark.parametrize(
        "preset",
        ["overlying_grid_opf", "overlying_grid_opf_spatial", "spatial_reduction_opf"],
    )
    def test_presets_contain_both_tasks_without_step_params(self, preset):
        cfg = load_config({"extends": preset})
        validate(cfg)
        # bare task names, so the timestep_selection block alone configures
        # them
        assert "set_timeindex" in cfg["pipeline"]
        assert "select_critical_timesteps" in cfg["pipeline"]


class TestOptimizeTaskDelegation:
    """task_optimize is thin: expand the flexibility selection and call
    edisgo.pm_optimize. The multi-interval split lives in pm_optimize and is
    tested in tests/opf/test_powermodels_opf.py."""

    def _capture(self, edisgo_obj):
        captured = {}

        def fake_pm_optimize(**kw):
            captured.update(kw)

        edisgo_obj.pm_optimize = fake_pm_optimize
        return captured

    def test_expands_flexible_shortcut_and_calls_pm_optimize(self, edisgo_obj):
        edisgo_obj.set_timeindex(pd.date_range("2035-01-01", periods=24, freq="h"))
        captured = self._capture(edisgo_obj)
        task_optimize(edisgo_obj, RunContext(), flexible=["heat_pumps", "storage"])
        # shortcut expanded to explicit name lists (empty ok if grid lacks type)
        assert "flexible_hps" in captured and "flexible_storage_units" in captured
        assert isinstance(captured["flexible_hps"], list)
        assert captured["threads"] == 8

    def test_flexible_defaults_to_config_flexibilities(self, edisgo_obj):
        """
        Without an explicit `flexible` param, the top-level flexibilities:
        list drives the selection — carrier names are mapped to the OPF-level
        selectors (electromobility→charging_points, home_batteries→storage).
        """
        captured = self._capture(edisgo_obj)
        ctx = RunContext(
            raw_config={"flexibilities": ["electromobility", "home_batteries"]}
        )
        task_optimize(edisgo_obj, ctx)
        assert captured["flexible_cps"] == list(
            edisgo_obj.topology.loads_df.loc[
                edisgo_obj.topology.loads_df.type == "charging_point"
            ].index
        )
        assert captured["flexible_storage_units"] == list(
            edisgo_obj.topology.storage_units_df.index
        )
        # carriers not listed stay empty
        assert captured["flexible_hps"] == []


class TestSpatialRestoreCarriesOPFResults:
    """
    spatial_restore swaps the working object back to the pre-OPF full-grid
    stash. That stash was deepcopied *before* the solve, so it carries a
    pristine, empty OPFResults; the results must be carried over explicitly
    or the run saves an empty opf_results/ directory (issue #760).

    map_reduced_results_to_full_grid is stubbed out here: it needs
    flexibility envelopes and a matching time index, and what is under test
    is the object swap, not the dispatch mapping.
    """

    @staticmethod
    def _stub_mapping(full_grid):
        """Neutralise the dispatch mapping, recording that it was called."""
        calls = []

        def fake_map(**kw):
            calls.append(kw)
            return full_grid

        full_grid.map_reduced_results_to_full_grid = fake_map
        return calls

    def test_opf_results_are_carried_onto_the_full_grid(self, edisgo_obj):
        full_grid = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        calls = self._stub_mapping(full_grid)

        # stand in for what from_powermodels writes onto the reduced grid
        slacks = pd.DataFrame({"cp": [0.1, 0.2], "hp": [0.3, 0.4]})
        edisgo_obj.opf_results.hv_requirement_slacks_t = slacks
        edisgo_obj.opf_results.status = "OPTIMAL"

        ctx = RunContext()
        ctx.full_grid_stash = full_grid
        result = task_spatial_restore(edisgo_obj, ctx)

        # the stash is what the pipeline continues with ...
        assert result is full_grid
        assert len(calls) == 1
        # ... and it no longer carries the empty pre-OPF results
        assert not result.opf_results.hv_requirement_slacks_t.empty
        pd.testing.assert_frame_equal(
            result.opf_results.hv_requirement_slacks_t, slacks
        )
        assert result.opf_results.status == "OPTIMAL"
        # the stash is cleared so a second restore is a no-op
        assert ctx.full_grid_stash is None

    def test_without_a_stash_the_optimized_grid_is_returned_unchanged(self, edisgo_obj):
        """
        Spatial reduction disabled: spatial_reduce left no stash, so the
        object optimize ran on is returned as-is - it already holds its own
        opf_results.
        """
        edisgo_obj.opf_results.status = "OPTIMAL"
        ctx = RunContext()
        assert ctx.full_grid_stash is None

        result = task_spatial_restore(edisgo_obj, ctx)

        assert result is edisgo_obj
        assert result.opf_results.status == "OPTIMAL"


@pytest.mark.parametrize("aggregation_mode", [False, True])
def test_curtailment_reaches_the_full_grid(aggregation_mode):
    """
    spatial_reduce -> optimize -> spatial_restore with the real reduction and
    write-back; only pm_optimize is replaced by what from_powermodels does
    with opf_version 3 and 4: it curtails the solar and wind feed-in of the
    reduced grid, here by a different fraction per generator and time step.

    The full grid must then satisfy what the OPF result means physically:
    every reduced generator's dispatch equals the sum of its full-grid
    members, so the feed-in towards the overlying grid is the one the OPF
    found; each member is curtailed by its representative's fraction, so no
    generator feeds in less than 0 or more than its uncurtailed feed-in;
    reactive power follows the curtailed active power at an unchanged Q/P
    ratio; and generators the OPF did not curtail keep their series.
    """
    edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
    edisgo.set_time_series_worst_case_analysis()
    # worst-case feed-in is proportional to p_nom; scale it per generator so
    # that a split by p_nom differs from the split by feed-in
    edisgo.timeseries._generators_active_power *= np.random.default_rng(1).uniform(
        0.5, 1.0, edisgo.timeseries.generators_active_power.shape
    )
    edisgo.set_time_series_reactive_power_control()
    p_before = edisgo.timeseries.generators_active_power.copy()
    q_before = edisgo.timeseries.generators_reactive_power.copy()
    gens_df = edisgo.topology.generators_df
    renewable = gens_df.index[gens_df.type.isin(["solar", "wind"])]
    others = gens_df.index.difference(renewable)

    ctx = RunContext(
        raw_config={
            "spatial_reduction": {
                "enabled": True,
                "mode": "kmeansdijkstra",
                "cluster_area": "feeder",
                "reduction_factor": 0.1,
                "aggregation_mode": aggregation_mode,
            }
        }
    )
    reduced = task_spatial_reduce(edisgo, ctx)
    red_gens = reduced.topology.generators_df
    red_renewable = red_gens.index[red_gens.type.isin(["solar", "wind"])]
    fraction = pd.DataFrame(
        np.random.default_rng(0).uniform(
            0.0, 1.0, (len(reduced.timeseries.timeindex), len(red_renewable))
        ),
        index=reduced.timeseries.timeindex,
        columns=red_renewable,
    )

    def fake_pm_optimize(**kw):
        reduced.timeseries._generators_active_power.loc[:, red_renewable] *= fraction

    reduced.pm_optimize = fake_pm_optimize
    task_optimize(reduced, ctx, flexible=[], opf_version=3)
    dispatch = reduced.timeseries.generators_active_power.copy()
    members = {
        name: old if isinstance(old, list) else [name]
        for name, old in red_gens.get(
            "old_name", pd.Series(None, index=red_gens.index, dtype=object)
        ).items()
    }
    full = task_spatial_restore(reduced, ctx)

    p = full.timeseries.generators_active_power
    q = full.timeseries.generators_reactive_power
    assert set(p.columns) == set(gens_df.index)
    # the dispatch of every reduced generator reaches the full grid in total
    for name, group in members.items():
        assert np.allclose(p[group].sum(axis=1), dispatch[name]), name
        # split in proportion to the members' uncurtailed feed-in
        fraction_of_group = dispatch[name] / p_before[group].sum(axis=1)
        expected = p_before[group].mul(fraction_of_group, axis=0).fillna(0.0)
        assert np.allclose(p[group], expected), name
    assert np.allclose(p[renewable].sum(axis=1), dispatch[red_renewable].sum(axis=1))
    # each generator stays between 0 and its uncurtailed feed-in
    assert (p >= -1e-9).all().all()
    assert (p <= p_before + 1e-9).all().all()
    # reactive power is scaled with the curtailed active power
    feeds_in = p_before.abs() > 1e-9
    ratio_before = (q_before / p_before)[feeds_in]
    ratio_after = (q / p.where(p.abs() > 1e-9))[feeds_in]
    curtailed_to_zero = p.abs() <= 1e-9
    assert np.allclose(
        ratio_after[~curtailed_to_zero].stack(),
        ratio_before[~curtailed_to_zero].stack(),
    )
    assert np.allclose(q[curtailed_to_zero].stack(), 0.0)
    # generators the OPF does not curtail keep their series
    assert np.allclose(p[others], p_before[others])
    assert np.allclose(q[others], q_before[others])


@pytest.mark.runonlinux
def test_opf_without_curtailment_request_keeps_the_feed_in():
    """
    spatial_reduce -> optimize -> spatial_restore with the real OPF
    (``opf_version`` 3) on the test grid, reduced to a tenth of its buses
    with merged generators. The overlying grid requests no curtailment, and
    the OPF may curtail less than requested but never more, so the full grid
    must come out of the write-back with the feed-in it went in with.

    The solver stops slightly short of zero curtailment (about 1e-4 MW in
    total, with or without spatial reduction), hence the absolute tolerance
    of 1 kW per generator. ``method="nc"`` solves with Ipopt, which needs no
    license, so the test also runs in CI.
    """
    edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
    edisgo.set_time_series_worst_case_analysis()
    ti = edisgo.timeseries.timeindex
    for attr in [
        "renewables_curtailment",
        "storage_units_active_power",
        "electromobility_active_power",
        "heat_pump_decentral_active_power",
        "heat_pump_central_active_power",
        "dsm_active_power",
    ]:
        setattr(edisgo.overlying_grid, attr, pd.Series(0.0, index=ti))
    p_before = edisgo.timeseries.generators_active_power.copy()
    q_before = edisgo.timeseries.generators_reactive_power.copy()

    ctx = RunContext(
        raw_config={
            "spatial_reduction": {
                "enabled": True,
                "mode": "kmeansdijkstra",
                "cluster_area": "feeder",
                "reduction_factor": 0.1,
                "aggregation_mode": True,
            }
        }
    )
    reduced = task_spatial_reduce(edisgo, ctx)
    reduced = task_optimize(reduced, ctx, flexible=[], opf_version=3, method="nc")
    full = task_spatial_restore(reduced, ctx)

    # opf_version 3 ran, with the curtailment requirement
    assert "curt" in full.opf_results.hv_requirement_slacks_t.columns
    p = full.timeseries.generators_active_power
    q = full.timeseries.generators_reactive_power
    assert set(p.columns) == set(p_before.columns)
    pd.testing.assert_frame_equal(
        p[p_before.columns], p_before, check_exact=False, atol=1e-3
    )
    pd.testing.assert_frame_equal(
        q[q_before.columns], q_before, check_exact=False, atol=1e-3
    )


def test_all_bundled_presets_validate():
    """
    Every bundled preset must pass the (metadata-driven) validator — this
    keeps the task requires/provides declarations in sync with real configs.
    """
    presets_dir = os.path.join(os.path.dirname(edisgo_run.__file__), "presets")
    presets = sorted(glob.glob(os.path.join(presets_dir, "*.yaml")))
    assert presets, "no bundled presets found"
    for path in presets:
        validate(load_config(path))


def test_spatial_reduce_with_null_block_is_a_noop():
    """``spatial_reduction: null`` (e.g. set by a config extending a preset)
    must behave like an absent block instead of crashing."""
    sentinel = object()
    ctx = RunContext(raw_config={"spatial_reduction": None})
    assert task_spatial_reduce(sentinel, ctx) is sentinel


def test_spatial_reduce_forwards_threads(edisgo_obj):
    """``threads`` of the spatial_reduction block reaches
    EDisGo.spatial_complexity_reduction."""
    captured = {}

    def fake_reduction(**kw):
        captured.update(kw)

    edisgo_obj.spatial_complexity_reduction = fake_reduction
    ctx = RunContext(raw_config={"spatial_reduction": {"enabled": True, "threads": 4}})
    task_spatial_reduce(edisgo_obj, ctx)
    assert captured["threads"] == 4
