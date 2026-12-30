import copy
import warnings

import numpy as np
import pandas as pd
import pytest

from edisgo import EDisGo
from edisgo.io import powermodels_io
from edisgo.io.powermodels_io import _get_time_elapsed_in_hours
from edisgo.tools.tools import aggregate_district_heating_components


class TestPowermodelsIO:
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
                "capacity": [4.0, 8.0, 8.0],
                "efficiency": [1.0, 1.0, 1.0],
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
                {"Charging_Point_LVGrid_6_1": [0.0, 0.0, 1.0, 2.0]},
                index=self.edisgo.timeseries.timeindex,
            ),
            "upper_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [1.0, 2.0, 2.0, 3.0]},
                index=self.edisgo.timeseries.timeindex,
            ),
            "upper_power": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [1.0, 1.0, 2.0, 1.0]},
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

    def test_to_powermodels(self):
        # test without flexibilities
        powermodels_network, hv_flex_dict = powermodels_io.to_powermodels(self.edisgo)

        assert len(powermodels_network["gen"].keys()) == 1 + 1
        assert len(powermodels_network["gen_slack"].keys()) == 1
        assert len(powermodels_network["gen_nd"].keys()) == 27
        assert len(powermodels_network["bus"].keys()) == 142
        assert len(powermodels_network["branch"].keys()) == 141
        assert len(powermodels_network["load"].keys()) == 50 + 1 + 3 + 1
        assert len(powermodels_network["storage"].keys()) == 0
        assert len(powermodels_network["electromobility"].keys()) == 0
        assert len(powermodels_network["heatpumps"].keys()) == 0
        assert len(powermodels_network["heat_storage"].keys()) == 0
        assert len(powermodels_network["dsm"].keys()) == 0
        assert powermodels_network["load"]["55"]["pd"] == 0.4
        assert powermodels_network["time_series"]["load"]["55"]["pd"] == [
            0.4,
            0.4,
            0.0,
            0.0,
        ]
        assert powermodels_network["time_series"]["gen"]["2"]["pg"] == [
            0.0,
            0.0,
            0.4,
            0.4,
        ]
        assert min(
            np.unique(
                np.isclose(
                    np.array(powermodels_network["time_series"]["load"]["36"]["pd"]),
                    self.edisgo.timeseries.loads_active_power[
                        powermodels_network["load"]["36"]["name"]
                    ].values,
                    atol=1e-3,
                )
            )
        )
        powermodels_network, hv_flex_dict = powermodels_io.to_powermodels(
            self.edisgo,
            opf_version=4,
            flexible_cps=["Charging_Point_LVGrid_6_1"],
            flexible_hps=self.edisgo.heat_pump.thermal_storage_units_df.index.values,
            flexible_loads=np.array(
                ["Load_retail_MVGrid_1_Load_aggregated_retail_MVGrid_1_1"]
            ),
            flexible_storage_units=self.edisgo.topology.storage_units_df.index.values,
        )
        assert len(powermodels_network["gen"].keys()) == 1
        assert len(powermodels_network["gen_slack"].keys()) == 1
        assert len(powermodels_network["gen_nd"].keys()) == 27
        assert len(powermodels_network["bus"].keys()) == 143
        assert len(powermodels_network["branch"].keys()) == 142
        assert len(powermodels_network["load"].keys()) == 50
        assert len(powermodels_network["storage"].keys()) == 1
        assert len(powermodels_network["electromobility"].keys()) == 1
        assert len(powermodels_network["heatpumps"].keys()) == 2 + 1
        assert len(powermodels_network["heat_storage"].keys()) == 2 + 1
        assert len(powermodels_network["dsm"].keys()) == 1
        assert len(powermodels_network["HV_requirements"].keys()) == 5
        assert min(
            np.unique(
                np.isclose(
                    powermodels_network["time_series"]["heatpumps"]["3"]["pd"],
                    self.edisgo.heat_pump.heat_demand_df[
                        "Heat_Pump_MVGrid_1_district_heating_2"
                    ],
                    atol=1e-3,
                )
            )
        )
        assert len(powermodels_network["dsm"].keys()) == 1
        assert min(
            np.unique(
                np.isclose(
                    hv_flex_dict["dsm"],
                    self.edisgo.overlying_grid.dsm_active_power
                    - self.edisgo.timeseries.loads_active_power[
                        "Load_industrial_LVGrid_5_1"
                    ],
                    atol=1e-3,
                )
            )
        )

    def test_to_powermodels_aligns_storage_units_soc_to_different_year(self, caplog):
        """
        OverlyingGrid.storage_units_soc may be indexed in a different
        calendar year than the EDisGo object's own timeindex (e.g. imported
        independently, see _build_battery_storage). It must be year-aligned
        (with a warning) onto edisgo.timeseries.timeindex plus one trailing
        step - not left in its original year, and not raise a KeyError.
        """
        edisgo_obj = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        edisgo_obj.set_time_series_worst_case_analysis()
        assert edisgo_obj.timeseries.timeindex[0].year == 1970

        soc_year = 2018
        edisgo_obj.overlying_grid.storage_units_soc = pd.Series(
            data=[0.5, 0.6, 0.7, 0.8],
            index=pd.date_range(f"{soc_year}-01-01", periods=4, freq="h"),
        )

        with caplog.at_level("WARNING"):
            powermodels_network, _ = powermodels_io.to_powermodels(
                edisgo_obj,
                flexible_storage_units=(
                    edisgo_obj.topology.storage_units_df.index.values
                ),
            )

        assert "OverlyingGrid.storage_units_soc" in caplog.text
        assert str(soc_year) in caplog.text
        assert "1970" in caplog.text

        # storage_units_soc is aligned to edisgo_obj's (1970) timeindex plus one
        # trailing step
        assert edisgo_obj.overlying_grid.storage_units_soc.index[0].year == 1970
        assert len(edisgo_obj.overlying_grid.storage_units_soc) == (
            len(edisgo_obj.timeseries.timeindex) + 1
        )

        storage = powermodels_network["storage"]["1"]
        assert not pd.isna(storage["soc_initial"])
        assert not pd.isna(storage["soc_end"])

    def test_to_powermodels_flexible_hps_without_thermal_storage(self):
        # flexible heat pumps without thermal storage get a storage with zero
        # capacity, also if no thermal storage is defined at all
        edisgo = copy.deepcopy(self.edisgo)
        flexible_hps = edisgo.heat_pump.thermal_storage_units_df.index.values
        edisgo.heat_pump.thermal_storage_units_df = pd.DataFrame(
            columns=["capacity", "efficiency", "state_of_charge_initial"]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message="The behavior of DataFrame concatenation with empty",
                category=FutureWarning,
            )
            powermodels_network, _ = powermodels_io.to_powermodels(
                edisgo, opf_version=1, flexible_hps=flexible_hps
            )

        heat_storage = powermodels_network["heat_storage"].values()
        assert len(heat_storage) == len(flexible_hps)
        assert all(storage["capacity"] == 0.0 for storage in heat_storage)
        assert all(storage["charge_efficiency"] == 0.0 for storage in heat_storage)

    def test_to_powermodels_hp_and_dsm_inputs_wider_than_timeindex(self):
        """
        Heat pump and DSM inputs that start before the time index are read for the
        time steps of the time index only, so the result is the same as with inputs
        cut to the time index.
        """
        flexible_hps = self.edisgo.heat_pump.thermal_storage_units_df.index.values
        flexible_loads = self.edisgo.dsm.p_max.columns.values
        kwargs = {
            "opf_version": 1,
            "flexible_hps": flexible_hps,
            "flexible_loads": flexible_loads,
        }
        expected, _ = powermodels_io.to_powermodels(
            copy.deepcopy(self.edisgo), **kwargs
        )

        edisgo = copy.deepcopy(self.edisgo)
        timeindex = edisgo.timeseries.timeindex

        def _widen(df):
            # two earlier time steps with values that must not reach the OPF
            earlier = pd.DataFrame(
                99.0,
                columns=df.columns,
                index=pd.date_range(
                    end=timeindex[0] - timeindex.freq, periods=2, freq=timeindex.freq
                ),
            )
            return pd.concat([earlier, df])

        for attr in ("heat_demand_df", "cop_df"):
            setattr(edisgo.heat_pump, attr, _widen(getattr(edisgo.heat_pump, attr)))
        for attr in ("p_min", "p_max", "e_min", "e_max"):
            setattr(edisgo.dsm, attr, _widen(getattr(edisgo.dsm, attr)))

        result, _ = powermodels_io.to_powermodels(edisgo, **kwargs)

        assert result["heatpumps"] == expected["heatpumps"]
        assert result["dsm"] == expected["dsm"]
        for kind in ("heatpumps", "dsm"):
            assert result["time_series"][kind] == expected["time_series"][kind]

    def test_to_powermodels_flexibility_bands_wider_than_timeindex(self):
        """
        Flexibility bands that span more time steps than the time index are read
        for the time steps of the time index only, both for the static values
        (p_max, e_min, e_max of the first time step) and for the time series.
        """
        edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        edisgo.set_time_series_worst_case_analysis()
        timeindex = edisgo.timeseries.timeindex

        edisgo.add_component(
            comp_type="load",
            type="charging_point",
            ts_active_power=pd.Series(index=timeindex, data=[0.5] * 4),
            ts_reactive_power="default",
            bus=edisgo.topology.buses_df.index[32],
            p_set=3,
        )

        # the flexibility bands start two time steps before the time index and
        # end two after it, so reading them by position gives other values
        wide_index = pd.date_range(
            timeindex[0] - 2 * timeindex.freq, periods=8, freq=timeindex.freq
        )
        edisgo.electromobility.flexibility_bands = {
            "lower_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [0.0] * 8}, index=wide_index
            ),
            "upper_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [5.0, 6, 9, 1, 2, 3, 4, 7]},
                index=wide_index,
            ),
            "upper_power": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [5.0, 6, 9, 1, 2, 3, 4, 7]},
                index=wide_index,
            ),
        }

        pm, _ = powermodels_io.to_powermodels(
            edisgo, flexible_cps=["Charging_Point_LVGrid_6_1"]
        )

        num_steps = pm["time_series"]["num_steps"]
        assert num_steps == len(timeindex)
        for key in ("p_max", "e_min", "e_max"):
            assert len(pm["time_series"]["electromobility"]["1"][key]) == num_steps
        assert pm["time_series"]["electromobility"]["1"]["p_max"] == [
            9.0,
            1.0,
            2.0,
            3.0,
        ]
        assert pm["electromobility"]["1"]["p_max"] == pytest.approx(9.0)

    def test_to_powermodels_flexibility_bands_wrong_calendar_raises(self):
        """
        Flexibility bands that do not cover the time index raise a KeyError
        instead of handing the OPF the values of other time steps.
        """
        edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        edisgo.set_time_series_worst_case_analysis()
        timeindex = edisgo.timeseries.timeindex

        edisgo.add_component(
            comp_type="load",
            type="charging_point",
            ts_active_power=pd.Series(index=timeindex, data=[0.5] * 4),
            ts_reactive_power="default",
            bus=edisgo.topology.buses_df.index[32],
            p_set=3,
        )

        wrong_index = pd.date_range("2035-01-01", periods=4, freq=timeindex.freq)
        edisgo.electromobility.flexibility_bands = {
            "lower_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [0.0] * 4}, index=wrong_index
            ),
            "upper_energy": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [1.0] * 4}, index=wrong_index
            ),
            "upper_power": pd.DataFrame(
                {"Charging_Point_LVGrid_6_1": [1.0] * 4}, index=wrong_index
            ),
        }

        with pytest.raises(KeyError):
            powermodels_io.to_powermodels(
                edisgo, flexible_cps=["Charging_Point_LVGrid_6_1"]
            )

    def test__get_pf(self):
        self.edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        self.edisgo.set_time_series_worst_case_analysis()

        # test mode None
        powermodels_network, hv_flex_dict = powermodels_io.to_powermodels(self.edisgo)
        for component in ["generator", "storage_unit"]:
            pf, sign = powermodels_io._get_pf(
                self.edisgo, powermodels_network, 1, component
            )
            assert pf == 0.9
            assert sign == -1
            pf, sign = powermodels_io._get_pf(
                self.edisgo, powermodels_network, 29, component
            )
            assert pf == 0.95
            assert sign == -1

        for component in ["heat_pump", "charging_point"]:
            for bus in [1, 29]:
                pf, sign = powermodels_io._get_pf(
                    self.edisgo, powermodels_network, bus, component
                )
                assert pf == 1
                assert sign == 1


class TestOverlyingGridTimeindexAlignment:
    """to_powermodels must read the overlying-grid requirements for the ACTIVE
    time index, not positionally off a wider one.

    Regression tests for openego/eDisGo#762.
    """

    @pytest.fixture
    def edisgo_obj(self):
        edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        edisgo.set_time_series_worst_case_analysis()
        return edisgo

    @staticmethod
    def _set_overlying_grid(edisgo, index, values):
        for attr in [
            "renewables_curtailment",
            "storage_units_active_power",
            "electromobility_active_power",
            "heat_pump_decentral_active_power",
            "heat_pump_central_active_power",
            "dsm_active_power",
        ]:
            setattr(edisgo.overlying_grid, attr, pd.Series(values, index=index))

    def test_hv_requirements_use_active_timeindex(self, edisgo_obj):
        """With the overlying grid narrowed to the active index, the scalar
        target and the per-time-step series belong to that interval."""
        a = edisgo_obj.timeseries.timeindex[:2]
        b = edisgo_obj.timeseries.timeindex[2:]
        full = a.union(b)
        # 1.0 over the first interval, 9.0 over the second
        self._set_overlying_grid(edisgo_obj, full, [1.0] * len(a) + [9.0] * len(b))
        # narrow BOTH the active index and the overlying grid to interval 2,
        # as _narrow_flex_inputs does per interval
        edisgo_obj.set_timeindex(b)
        self._set_overlying_grid(edisgo_obj, b, [9.0] * len(b))

        pm, hv_flex_dict = powermodels_io.to_powermodels(edisgo_obj, opf_version=3)

        # the scalar target for network 1 is interval 2's first value, not
        # interval 1's
        assert pm["HV_requirements"]["1"]["P"] == pytest.approx(9.0)
        # and the per-time-step series covers only interval 2
        assert len(pm["time_series"]["HV_requirements"]["1"]["P"]) == len(b)
        assert pm["time_series"]["HV_requirements"]["1"]["P"] == [9.0] * len(b)

    def test_raises_when_overlying_grid_does_not_cover_timeindex(self, edisgo_obj):
        """A requirement series that misses time steps of the active index
        raises instead of being read positionally."""
        full = edisgo_obj.timeseries.timeindex
        # overlying grid covers only the first two steps ...
        self._set_overlying_grid(edisgo_obj, full[:2], [1.0, 1.0])
        # ... while the optimization runs on all four
        with pytest.raises(ValueError, match="do not cover the time index"):
            powermodels_io.to_powermodels(edisgo_obj, opf_version=3)

    def test_error_names_attributes_and_missing_steps(self, edisgo_obj):
        """The error message names the offending attribute and step count."""
        full = edisgo_obj.timeseries.timeindex
        self._set_overlying_grid(edisgo_obj, full, [1.0] * len(full))
        # shorten a single attribute
        edisgo_obj.overlying_grid.electromobility_active_power = pd.Series(
            [1.0], index=full[:1]
        )
        with pytest.raises(ValueError) as exc:
            powermodels_io.to_powermodels(edisgo_obj, opf_version=3)
        assert "electromobility_active_power" in str(exc.value)
        # (missing, additional) for that attribute
        assert f"({len(full) - 1}, 0)" in str(exc.value)

    def test_raises_when_overlying_grid_is_wider_than_timeindex(self, edisgo_obj):
        """The reported failure mode: the active index is narrowed to one
        interval but the overlying grid still spans all of them, so the
        positional reads take the wrong interval's values."""
        full = edisgo_obj.timeseries.timeindex
        a, b = full[:2], full[2:]
        self._set_overlying_grid(edisgo_obj, full, [1.0] * len(a) + [9.0] * len(b))
        # narrow the active index only -- the overlying grid stays wide
        edisgo_obj.set_timeindex(b)
        with pytest.raises(ValueError, match="do not cover the time index"):
            powermodels_io.to_powermodels(edisgo_obj, opf_version=3)

    def test_empty_overlying_grid_still_falls_back(self, edisgo_obj):
        """An absent overlying grid is not a coverage error — it keeps the
        existing fallback to opf_version 2."""
        pm, hv_flex_dict = powermodels_io.to_powermodels(edisgo_obj, opf_version=3)
        assert pm["opf_version"] == 2

    def test_no_check_for_opf_version_below_three(self, edisgo_obj):
        """opf_version 1 and 2 do not use HV requirements, so a short
        overlying-grid series is irrelevant and must not raise."""
        full = edisgo_obj.timeseries.timeindex
        self._set_overlying_grid(edisgo_obj, full[:1], [1.0])
        pm, hv_flex_dict = powermodels_io.to_powermodels(edisgo_obj, opf_version=2)
        assert pm["opf_version"] == 2


# test _get_time_elapsed_in_hours for inter-timestep couplings in
# Julia to simulate
# 1) timesteps <1h, 1h, 2h, >24h and
# 2) whether too few, non-equidistant or
#    negative timestamps raise an error
def _snapshots(*timestamps):
    return pd.to_datetime(timestamps)


# 1) test various snapshot intervals and expected time elapsed in hours
@pytest.mark.parametrize(
    ("snapshots", "expected"),
    [
        (pd.date_range("2035-01-01", periods=3, freq="15min"), 0.25),
        (pd.date_range("2035-01-01", periods=3, freq="h"), 1.0),
        (pd.date_range("2035-01-01", periods=3, freq="2h"), 2.0),
        (_snapshots("2035-01-01 00:00", "2035-01-02 01:00"), 25.0),
    ],
)
# test expected time elapsed in hours for above defined snapshot intervals
def test_get_time_elapsed_in_hours(snapshots, expected):
    assert _get_time_elapsed_in_hours(snapshots) == pytest.approx(expected)


# 2) test three other cases:
# 1. not enough snapshots (1 snapshot)
# 2. non-equidistant snapshots (15min, 1h, 1h 15min)
# 3. negative time elapsed (snapshots in reverse order)
@pytest.mark.parametrize(
    ("snapshots", "error_message"),
    [
        (
            _snapshots("2035-01-01 00:00"),
            "At least two snapshots",
        ),
        (
            _snapshots(
                "2035-01-01 00:00",
                "2035-01-01 00:15",
                "2035-01-01 01:15",
            ),
            "equidistant",
        ),
        (
            _snapshots(
                "2035-01-01 01:00",
                "2035-01-01 00:00",
            ),
            "positive",
        ),
    ],
)
# test that ValueError is raised for the above three cases
def test_get_time_elapsed_in_hours_raises(snapshots, error_message):
    with pytest.raises(ValueError, match=error_message):
        _get_time_elapsed_in_hours(snapshots)


class TestWarnHeatBalanceSlacks:
    """Warning about the heat balance slacks `phps2` and `phss`."""

    @staticmethod
    def _opf_results(hp_slack, hs_slack):
        from edisgo.opf.results.opf_result_class import OPFResults

        results = OPFResults()
        results.grid_slacks_t.hp_operation_slack = hp_slack
        results.heat_storage_t.p_slack = hs_slack
        return results

    @staticmethod
    def _slack(values, name="hp_1"):
        index = pd.date_range("2035-01-01", periods=len(values), freq="h")
        return pd.DataFrame({name: values}, index=index)

    @pytest.mark.parametrize("case", ["within_tolerance", "without_heat_pumps"])
    def test_no_warning(self, case, caplog):
        tol = powermodels_io.HEAT_SLACK_TOLERANCE
        if case == "within_tolerance":
            results = self._opf_results(
                self._slack([0.0, tol, -tol, np.nan]),
                self._slack([tol, 0.0, 0.0, 0.0]),
            )
        else:
            results = self._opf_results(pd.DataFrame(), pd.DataFrame())
        with caplog.at_level("WARNING"):
            powermodels_io._warn_heat_balance_slacks(results, 1.0, 1)
        assert caplog.records == []

    def test_warns_about_hp_operation_slack(self, caplog):
        hp_slack = pd.concat(
            [self._slack([0.0, 0.5, 1.5]), self._slack([0.0] * 3, name="hp_2")],
            axis=1,
        )
        results = self._opf_results(hp_slack, self._slack([0.0] * 3))
        with caplog.at_level("WARNING"):
            powermodels_io._warn_heat_balance_slacks(results, 0.25, 1)
        assert len(caplog.records) == 1
        msg = caplog.records[0].getMessage()
        assert "'phps2'" in msg
        assert "heat_pump.heat_demand_df" in msg
        assert "overlying grid" not in msg
        # Heat pump, number of time steps, energy with 15 min time steps and the
        # time step of the maximum.
        assert "hp_1: 2 time step(s), 0.5 MWh_el in total" in msg
        assert "maximum 1.5 MW at 2035-01-01 02:00:00" in msg
        assert "hp_2" not in msg

    @pytest.mark.parametrize("opf_version", [3, 4])
    def test_warns_about_heat_storage_slack(self, opf_version, caplog):
        results = self._opf_results(
            self._slack([0.0] * 2), self._slack([2.0, 0.0], name="hp_1")
        )
        with caplog.at_level("WARNING"):
            powermodels_io._warn_heat_balance_slacks(results, 1.0, opf_version)
        assert len(caplog.records) == 1
        msg = caplog.records[0].getMessage()
        assert "'phss'" in msg
        assert "hp_1: 1 time step(s), 2 MWh_th in total" in msg
        # With an overlying grid, its heat pump requirement is a possible cause.
        assert "heat pump requirement of the overlying grid" in msg

    def test_lists_at_most_ten_components(self, caplog):
        index = pd.date_range("2035-01-01", periods=1, freq="h")
        hp_slack = pd.DataFrame(
            1.0, index=index, columns=[f"hp_{i}" for i in range(12)]
        )
        results = self._opf_results(hp_slack, pd.DataFrame())
        with caplog.at_level("WARNING"):
            powermodels_io._warn_heat_balance_slacks(results, 1.0, 1)
        msg = caplog.records[0].getMessage()
        assert "hp_9:" in msg
        assert "hp_10:" not in msg
        assert "... and 2 more" in msg
