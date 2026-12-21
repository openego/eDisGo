import numpy as np
import pandas as pd
import pytest

from edisgo import EDisGo
from edisgo.flex_opt import costs as costs_mod


class TestCosts:
    @classmethod
    def setup_class(self):
        self.edisgo = EDisGo(ding0_grid=pytest.ding0_test_network_path)
        self.edisgo.set_time_series_worst_case_analysis()
        self.edisgo.analyze()

    def test_costs(self):
        # manually add one reinforced HV/MV and MV/LV transformer
        hv_mv_trafo = self.edisgo.topology.transformers_hvmv_df.loc[
            "MVStation_1_transformer_1"
        ]
        hv_mv_trafo.name = "MVStation_1_transformer_reinforced_2"
        self.edisgo.topology.transformers_hvmv_df = pd.concat(
            [
                self.edisgo.topology.transformers_hvmv_df,
                hv_mv_trafo.to_frame().T,
            ]
        )
        mv_lv_trafo = self.edisgo.topology.transformers_df.loc[
            "LVStation_1_transformer_1"
        ]
        mv_lv_trafo.name = "LVStation_1_transformer_reinforced_1"
        self.edisgo.topology.transformers_df.drop(
            "LVStation_1_transformer_1", inplace=True
        )
        self.edisgo.topology.transformers_df = pd.concat(
            [
                self.edisgo.topology.transformers_df,
                mv_lv_trafo.to_frame().T,
            ]
        )

        self.edisgo.results.equipment_changes = pd.DataFrame(
            {
                "iteration_step": [1, 1, 1, 1, 1, 2, 4, 0],
                "change": [
                    "added",
                    "added",
                    "removed",
                    "changed",
                    "changed",
                    "changed",
                    "changed",
                    "added",
                ],
                "equipment": [
                    "MVStation_1_transformer_reinforced_2",
                    "LVStation_1_transformer_reinforced_1",
                    "LVStation_1_transformer_1",
                    "NA2XS2Y 3x1x185 RM/25",
                    "48-AL1/8-ST1A",
                    "NA2XS2Y 3x1x185 RM/25",
                    "NAYY 4x1x35",
                    "dummy_gen",
                ],
                "quantity": [1, 1, 1, 2, 1, 1, 3, 1],
            },
            index=[
                "MVGrid_1_station",
                "LVGrid_1_station",
                "LVGrid_1_station",
                "Line_10006",
                "Line_10019",
                "Line_10019",
                "Line_50000002",
                "dummy_gen",
            ],
        )

        costs = costs_mod.grid_expansion_costs(self.edisgo)

        assert len(costs) == 4
        assert (
            costs.loc["MVStation_1_transformer_reinforced_2", "voltage_level"]
            == "hv/mv"
        )
        assert costs.loc["MVStation_1_transformer_reinforced_2", "quantity"] == 1
        assert costs.loc["MVStation_1_transformer_reinforced_2", "total_costs"] == 1000
        assert (
            costs.loc["LVStation_1_transformer_reinforced_1", "voltage_level"]
            == "mv/lv"
        )
        assert costs.loc["LVStation_1_transformer_reinforced_1", "quantity"] == 1
        assert costs.loc["LVStation_1_transformer_reinforced_1", "total_costs"] == 10
        assert np.isclose(costs.loc["Line_10019", "total_costs"], 32.3082)
        assert np.isclose(costs.loc["Line_10019", "length"], 0.40385)
        assert costs.loc["Line_10019", "quantity"] == 1
        assert costs.loc["Line_10019", "type"] == "48-AL1/8-ST1A"
        assert costs.loc["Line_10019", "voltage_level"] == "mv"
        assert np.isclose(costs.loc["Line_50000002", "total_costs"], 2.34)
        assert np.isclose(costs.loc["Line_50000002", "length"], 0.03)
        assert costs.loc["Line_50000002", "quantity"] == 1
        assert costs.loc["Line_50000002", "type"] == "NAYY 4x1x35"
        assert costs.loc["Line_50000002", "voltage_level"] == "lv"

    def test_line_expansion_costs(self):
        costs = costs_mod.line_expansion_costs(self.edisgo)
        assert len(costs) == len(self.edisgo.topology.lines_df)
        assert (costs.index == self.edisgo.topology.lines_df.index).all()
        assert len(costs[costs.voltage_level == "mv"]) == len(
            self.edisgo.topology.mv_grid.lines_df
        )
        assert np.isclose(costs.at["Line_10003", "costs_earthworks"], 0.083904 * 60)
        assert np.isclose(costs.at["Line_10003", "costs_cable"], 0.083904 * 20)
        assert costs.at["Line_10003", "voltage_level"] == "mv"
        assert np.isclose(costs.at["Line_10000015", "costs_earthworks"], 1.53)
        assert np.isclose(costs.at["Line_10000015", "costs_cable"], 0.27)
        assert costs.at["Line_10000015", "voltage_level"] == "lv"

        costs = costs_mod.line_expansion_costs(
            self.edisgo, ["Line_10003", "Line_10000015"]
        )
        assert len(costs) == 2
        assert (costs.index.values == ["Line_10003", "Line_10000015"]).all()
        assert np.isclose(costs.at["Line_10003", "costs_earthworks"], 0.083904 * 60)
        assert np.isclose(costs.at["Line_10003", "costs_cable"], 0.083904 * 20)
        assert costs.at["Line_10003", "voltage_level"] == "mv"
        assert np.isclose(costs.at["Line_10000015", "costs_earthworks"], 1.53)
        assert np.isclose(costs.at["Line_10000015", "costs_cable"], 0.27)
        assert costs.at["Line_10000015", "voltage_level"] == "lv"

    def test_transformer_expansion_costs(self):
        costs = costs_mod.transformer_expansion_costs(self.edisgo)
        transformers_df = pd.concat(
            [
                self.edisgo.topology.transformers_df,
                self.edisgo.topology.transformers_hvmv_df,
            ]
        )
        assert len(costs) == len(transformers_df)
        assert sorted(costs.index) == sorted(transformers_df.index)
        assert len(costs[costs.voltage_level == "hv/mv"]) == len(
            self.edisgo.topology.transformers_hvmv_df
        )
        assert np.isclose(costs.at["MVStation_1_transformer_1", "costs"], 1000)
        assert costs.at["MVStation_1_transformer_1", "voltage_level"] == "hv/mv"
        assert np.isclose(costs.at["LVStation_4_transformer_2", "costs"], 10)
        assert costs.at["LVStation_4_transformer_2", "voltage_level"] == "mv/lv"

        costs = costs_mod.transformer_expansion_costs(
            self.edisgo, ["LVStation_5_transformer_1"]
        )
        assert len(costs) == 1
        assert np.isclose(costs.at["LVStation_5_transformer_1", "costs"], 10)
        assert costs.at["LVStation_5_transformer_1", "voltage_level"] == "mv/lv"


class TestGridConnectionCosts:
    def test_grid_connection_costs(self):
        edisgo = EDisGo(
            ding0_grid=pytest.ding0_test_network_5_path, legacy_ding0_grids=False
        )
        buses_before = edisgo.topology.buses_df.index
        lines_before = edisgo.topology.lines_df.index
        building_bus = "BranchTee_mvgd_35792_lvgd_1222580000_building_35398303"

        # component at existing bus does not cause connection costs
        edisgo.add_component("load", bus=building_bus, type="heat_pump", p_set=0.01)
        # components in MV, one connected to the MV station (voltage level 4)
        names = [
            edisgo.integrate_component_based_on_geolocation(
                comp_type="charging_point",
                geolocation=(x, y),
                voltage_level=voltage_level,
                add_ts=False,
                p_set=1.0,
                sector="hpc",
            )
            for x, y, voltage_level in [
                (10.1045, 52.3135, 5),
                (10.105, 52.31, 4),
            ]
        ]
        costs = costs_mod.grid_connection_costs(edisgo, buses_before)

        assert sorted(costs.components) == sorted(names)
        assert (costs.voltage_level == "mv").all()
        lines_df = edisgo.topology.lines_df.loc[costs.index]
        assert costs.length.tolist() == pytest.approx(lines_df.length.tolist())
        # MV cable costs incl. earthwork are 80 kEUR/km (rural) or 140 kEUR/km
        # (urban)
        costs_per_km = costs.costs / costs.length
        assert costs_per_km.round(6).isin([80.0, 140.0]).all()
        # the MV line the first component is connected to is split into two new
        # lines, which are not connection lines
        new_lines = edisgo.topology.lines_df.index.difference(lines_before)
        assert len(new_lines) == 4
        assert set(costs.index) < set(new_lines)
