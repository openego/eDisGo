import logging

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from edisgo import EDisGo
from edisgo.io import storage_import


@pytest.fixture
def mock_home_battery_query(monkeypatch):
    """Replace the OEP battery query and return fresh synthetic data per call."""

    def install_mock(batteries_df):
        query_mock = Mock(
            side_effect=lambda *args, **kwargs: batteries_df.copy(deep=True)
        )
        monkeypatch.setattr(
            storage_import,
            "_query_home_batteries_oedb",
            query_mock,
        )
        return query_mock

    return install_mock


class TestStorageImport:
    @pytest.fixture(autouse=True)
    def setup_class(self):
        self.edisgo = EDisGo(
            ding0_grid=pytest.ding0_test_network_3_path, legacy_ding0_grids=False
        )

    def setup_home_batteries_data(self):
        df = pd.DataFrame(
            data={
                "p_nom": [0.005, 0.15, 2.0],
                "capacity": [1.0, 1.0, 1.0],
                "building_id": [444312, 445710, 446933],
            },
            index=[1, 2, 3],
        )
        return df

    def test_home_batteries_oedb_offline(self, caplog, mock_home_battery_query):
        batteries_df = self.setup_home_batteries_data()
        query_mock = mock_home_battery_query(batteries_df)

        # test without new PV rooftop plants
        with caplog.at_level(logging.DEBUG):
            integrated_storages = storage_import.home_batteries_oedb(
                self.edisgo,
                scenario="eGon2035",
                engine=None,
            )
        storage_df = self.edisgo.topology.storage_units_df
        assert len(integrated_storages) == 3
        assert len(storage_df) == 3
        assert np.isclose(storage_df.p_nom.sum(), 2.155)
        assert "2.15 MW of home batteries integrated." in caplog.text
        assert (
            "Of this 2.15 MW do not have a generator with the same building ID."
            in caplog.text
        )
        caplog.clear()

        # test with new PV rooftop plants
        self.edisgo = EDisGo(
            ding0_grid=pytest.ding0_test_network_3_path, legacy_ding0_grids=False
        )
        loads_by_building = self.edisgo.topology.loads_df.drop_duplicates(
            subset=["building_id"]
        ).set_index("building_id")
        pv_df = pd.DataFrame(
            {
                "bus": [
                    loads_by_building.at[building_id, "bus"]
                    for building_id in batteries_df.building_id
                ],
                "p_nom": [0.01, 0.02, 0.03],
                "type": "solar",
                "building_id": batteries_df.building_id.to_list(),
            },
            index=[
                f"Generator_PV_{building_id}"
                for building_id in batteries_df.building_id
            ],
        )
        self.edisgo.topology.generators_df = pd.concat(
            [self.edisgo.topology.generators_df, pv_df]
        )

        with caplog.at_level(logging.DEBUG):
            integrated_storages = storage_import.home_batteries_oedb(
                self.edisgo,
                scenario="eGon2035",
                engine=None,
            )
        storage_df = self.edisgo.topology.storage_units_df
        assert len(integrated_storages) == 3
        assert len(storage_df) == 3
        assert np.isclose(storage_df.p_nom.sum(), 2.155)
        assert "2.15 MW of home batteries integrated." in caplog.text
        assert "do not have a generator with the same building ID." not in caplog.text

        assert query_mock.call_count == 2
        for call in query_mock.call_args_list:
            assert call.kwargs["engine"] is None
            assert call.kwargs["scenario"] == "eGon2035"
            assert set(call.kwargs["building_ids"]) == set(
                self.edisgo.topology.loads_df.building_id.dropna().unique()
            )
            assert (
                call.kwargs["upper_power_limit"]
                == self.edisgo.config["grid_connection"]["upper_limit_voltage_level_4"]
            )

    @pytest.mark.oep
    def test_query_home_batteries_oedb_live(self, oep_engine):
        building_ids = self.edisgo.topology.loads_df.building_id.dropna().unique()
        upper_power_limit = self.edisgo.config["grid_connection"][
            "upper_limit_voltage_level_4"
        ]

        batteries_df = storage_import._query_home_batteries_oedb(
            engine=oep_engine,
            scenario="eGon2035",
            building_ids=building_ids,
            upper_power_limit=upper_power_limit,
            limit=2,
        )

        assert 0 < len(batteries_df) <= 2
        assert {"building_id", "p_nom", "capacity"}.issubset(batteries_df.columns)
        assert set(batteries_df.building_id).issubset(set(building_ids))
        assert (batteries_df.p_nom <= upper_power_limit).all()

    def test__grid_integration(self, caplog):
        # ############### test without PV rooftop ###############

        # manipulate bus of the largest storage to be an MV bus
        loads_df = self.edisgo.topology.loads_df
        bus_bat_voltage_level_5_building = loads_df[loads_df.building_id == 446933].bus[
            0
        ]
        self.edisgo.topology.buses_df.at[bus_bat_voltage_level_5_building, "v_nom"] = (
            20.0
        )

        with caplog.at_level(logging.DEBUG):
            integrated_bat_1 = storage_import._home_batteries_grid_integration(
                self.edisgo, self.setup_home_batteries_data()
            )

        storage_df = self.edisgo.topology.storage_units_df
        assert len(storage_df) == 3
        # check that smallest storage is integrated at same bus as building
        bus_bat_voltage_level_7 = storage_df[storage_df.p_nom == 0.005].bus[0]
        assert (
            loads_df[loads_df.building_id == 444312].bus.values
            == bus_bat_voltage_level_7
        ).all()
        # check that medium storage cannot be integrated at same bus as building
        bus_bat_voltage_level_6 = storage_df[storage_df.p_nom == 0.15].bus[0]
        line_bat_voltage_level_6 = self.edisgo.topology.lines_df[
            self.edisgo.topology.lines_df.bus1 == bus_bat_voltage_level_6
        ]
        assert (
            line_bat_voltage_level_6.bus0[0]
            in self.edisgo.topology.transformers_df.bus1.values
        )
        # check that largest storage can be connected to building because the building
        # is already connected to the MV
        bus_bat_voltage_level_5 = storage_df[storage_df.p_nom == 2.0].bus[0]
        assert bus_bat_voltage_level_5 == bus_bat_voltage_level_5_building

        assert "2.15 MW of home batteries integrated." in caplog.text
        assert (
            "Of this 2.15 MW do not have a generator with the same building ID."
            in caplog.text
        )
        assert (
            "0.15 MW of home battery capacity was integrated at a new bus."
            in caplog.text
        )

        # check of duplicated names
        integrated_bat_2 = storage_import._home_batteries_grid_integration(
            self.edisgo, self.setup_home_batteries_data()
        )
        storage_df = self.edisgo.topology.storage_units_df
        assert len(storage_df) == 6
        assert len([_ for _ in integrated_bat_2 if _ not in integrated_bat_1]) == 3

        caplog.clear()

        # ############### test with PV rooftop ###############

        # set up PV data - first one is at same bus as building, second one at higher
        # voltage level
        pv_df = pd.DataFrame(
            data={
                "bus": [
                    "BranchTee_mvgd_33535_lvgd_1164120011_building_442002",
                    "BusBar_mvgd_33535_lvgd_1164120011_LV",
                ],
                "p_nom": [0.005, 0.15],
                "type": ["solar", "solar"],
                "building_id": [442002, 445710],
            },
            index=[1, 2],
        )
        self.edisgo.topology.generators_df = pd.concat(
            [self.edisgo.topology.generators_df, pv_df]
        )
        with caplog.at_level(logging.DEBUG):
            integrated_bat_3 = storage_import._home_batteries_grid_integration(
                self.edisgo, self.setup_home_batteries_data()
            )
        storage_df = self.edisgo.topology.storage_units_df.loc[integrated_bat_3, :]
        assert len(self.edisgo.topology.storage_units_df) == 9

        # check that smallest storage is integrated at same bus as PV system
        bus_bat_voltage_level_7 = storage_df[storage_df.p_nom == 0.005].bus[0]
        assert (
            loads_df[loads_df.building_id == 444312].bus.values
            == bus_bat_voltage_level_7
        ).all()
        # check that medium storage is integrated at same bus as PV system
        bus_bat_voltage_level_6 = storage_df[storage_df.p_nom == 0.15].bus[0]
        assert "BusBar_mvgd_33535_lvgd_1164120011_LV" == bus_bat_voltage_level_6
        # check that largest storage can be connected to building because the building
        # is already connected to the MV
        bus_bat_voltage_level_5 = storage_df[storage_df.p_nom == 2.0].bus[0]
        assert bus_bat_voltage_level_5 == bus_bat_voltage_level_5_building

        assert "2.15 MW of home batteries integrated." in caplog.text
        assert (
            "Of this 2.00 MW do not have a generator with the same building ID."
            in caplog.text
        )
        assert (
            "of home battery capacity was integrated at a new bus." not in caplog.text
        )


class TestRegonHomeBatteryImport:
    """Matching of home batteries in a ding0 grid with those of a reGon scenario."""

    def test_home_batteries_oedb_regon(self, mock_home_battery_query):
        mock_home_battery_query(
            pd.DataFrame(
                {
                    # two batteries in building with battery in grid (aggregated),
                    # unchanged battery and new battery
                    "building_id": [35398304, 35398304, 35409052, 35398303],
                    "p_nom": [0.002, 0.003, 0.0192, 0.005],
                    "capacity": [0.012, 0.018, 0.1152, 0.05],
                }
            )
        )
        edisgo = EDisGo(
            ding0_grid=pytest.ding0_test_network_5_path, legacy_ding0_grids=False
        )
        storage_before = edisgo.topology.storage_units_df.copy()
        integrated = storage_import.home_batteries_oedb(
            edisgo, scenario="reGon2037", engine=None
        )
        storage_df = edisgo.topology.storage_units_df

        # building ID of ding0 home batteries is kept when importing the grid
        assert storage_before.building_id.notna().all()
        # batteries in grid and scenario keep name and grid connection
        changed = "Storage_mvgd_35792_lvgd_1222580000_5_home_storage"
        unchanged = "Storage_mvgd_35792_lvgd_1228760000_10_home_storage"
        assert storage_df.at[changed, "p_nom"] == pytest.approx(0.005)
        assert storage_df.at[changed, "max_hours"] == pytest.approx(6.0)
        assert storage_df.at[unchanged, "p_nom"] == pytest.approx(0.0192)
        assert storage_df.loc[[changed, unchanged], "bus"].equals(
            storage_before.loc[[changed, unchanged], "bus"]
        )
        # batteries not in scenario are removed, new battery is integrated
        assert len(storage_before) == 16
        assert len(storage_df) == 3
        assert storage_df.at["Storage_35398303", "max_hours"] == pytest.approx(10.0)
        assert set(integrated) == {changed, unchanged, "Storage_35398303"}
        edisgo.topology.check_integrity()
