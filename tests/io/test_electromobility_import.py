import os
import shutil

from collections import Counter
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from edisgo.edisgo import EDisGo
from edisgo.io import electromobility_import
from edisgo.tools.geo import mv_grid_gdf


@pytest.fixture
def mock_oep_emobility_query(monkeypatch):
    """Replace one OEP electromobility query with synthetic return data."""

    def install_mock(function_name, return_value):
        query_mock = Mock(return_value=return_value)
        monkeypatch.setattr(electromobility_import, function_name, query_mock)
        return query_mock

    return install_mock


class TestElectromobilityImport:
    """
    Tests all functions in electromobility_import.py.

    """

    @classmethod
    def setup_class(cls):
        cls.ding0_path = pytest.ding0_test_network_2_path
        cls.simbev_path = pytest.simbev_example_scenario_path
        cls.tracbev_path = pytest.tracbev_example_scenario_path
        cls.standing_times_path = cls.simbev_path
        cls.charging_strategies = ["dumb", "reduced", "residual"]

        cls.edisgo_obj = EDisGo(ding0_grid=cls.ding0_path)
        timeindex = pd.date_range("1/1/2011", periods=24 * 7, freq="H")
        cls.edisgo_obj.set_timeindex(timeindex)

        cls.edisgo_obj.resample_timeseries()

    def test_import_electromobility(self):
        electromobility_import.import_electromobility_from_dir(
            self.edisgo_obj, self.simbev_path, self.tracbev_path
        )

        electromobility = self.edisgo_obj.electromobility

        # The number of files should be the same as the maximum car id + 1 (starts with
        # zero)
        files = 0

        for dirpath, dirnames, filenames in os.walk(self.standing_times_path):
            files += len([f for f in filenames if f.endswith(".csv")])

        assert electromobility.charging_processes_df.car_id.max() == files - 1
        assert isinstance(electromobility.eta_charging_points, float)
        assert isinstance(electromobility.simulated_days, int)
        assert isinstance(electromobility.stepsize, int)
        assert len(electromobility.potential_charging_parks_gdf.columns) == 4
        # There should be as many potential charging parks in the DataFrame as in the
        # generator object
        assert len(electromobility.potential_charging_parks_gdf) == len(
            list(electromobility.potential_charging_parks)
        )

    def test_assure_minimum_potential_charging_parks(self):
        self.edisgo_obj.electromobility.charging_processes_df = (
            electromobility_import.read_csvs_charging_processes(self.simbev_path)
        )
        pot_cp_gdf_raw = electromobility_import.read_gpkg_potential_charging_parks(
            self.tracbev_path, self.edisgo_obj
        )

        # manipulate data in order to catch every case handled in assure_minimum...
        # drop hpc charging point to have no hpc points available
        hpc_points = pot_cp_gdf_raw[pot_cp_gdf_raw.use_case == "hpc"].index
        pot_cp_gdf_raw = pot_cp_gdf_raw.drop(hpc_points)
        # drop all but one work charging point
        work_points = pot_cp_gdf_raw[pot_cp_gdf_raw.use_case == "work"].index
        pot_cp_gdf_raw = pot_cp_gdf_raw.drop(work_points[1:])

        pot_cp_gdf = electromobility_import.assure_minimum_potential_charging_parks(
            self.edisgo_obj, pot_cp_gdf_raw, gc_to_car_rate_work=0.3
        )

        assert len(pot_cp_gdf_raw) < len(pot_cp_gdf)
        assert len(pot_cp_gdf[pot_cp_gdf.use_case == "hpc"]) == 32
        assert len(pot_cp_gdf[pot_cp_gdf.use_case == "work"]) == 4

    def test_distribute_charging_demand(self):
        # test user friendly
        electromobility_import.distribute_charging_demand(self.edisgo_obj)

        electromobility = self.edisgo_obj.electromobility

        total_charging_demand_at_charging_parks = sum(
            cp.charging_processes_df.chargingdemand_kWh.sum()
            for cp in list(electromobility.potential_charging_parks)
            if cp.designated_charging_point_capacity > 0
        )

        total_charging_demand = (
            electromobility.charging_processes_df.chargingdemand_kWh.sum()
        )

        assert round(total_charging_demand_at_charging_parks, 0) == round(
            total_charging_demand, 0
        )

        # test grid friendly
        self.edisgo_obj = EDisGo(ding0_grid=self.ding0_path)
        timeindex = pd.date_range("1/1/2011", periods=24 * 7, freq="H")
        self.edisgo_obj.set_timeindex(timeindex)
        self.edisgo_obj.resample_timeseries()

        electromobility_import.import_electromobility_from_dir(
            self.edisgo_obj, self.simbev_path, self.tracbev_path
        )
        electromobility_import.distribute_charging_demand(
            self.edisgo_obj, mode="grid_friendly"
        )

        electromobility = self.edisgo_obj.electromobility

        total_charging_demand_at_charging_parks = sum(
            cp.charging_processes_df.chargingdemand_kWh.sum()
            for cp in list(electromobility.potential_charging_parks)
            if cp.designated_charging_point_capacity > 0
        )

        total_charging_demand = (
            electromobility.charging_processes_df.chargingdemand_kWh.sum()
        )

        assert round(total_charging_demand_at_charging_parks, 0) == round(
            total_charging_demand, 0
        )

        # test weight factors
        self.edisgo_obj = EDisGo(ding0_grid=self.ding0_path)
        timeindex = pd.date_range("1/1/2011", periods=24 * 7, freq="H")
        self.edisgo_obj.set_timeindex(timeindex)
        self.edisgo_obj.resample_timeseries()

        electromobility_import.import_electromobility_from_dir(
            self.edisgo_obj, self.simbev_path, self.tracbev_path
        )
        electromobility_import.distribute_charging_demand(
            self.edisgo_obj,
            generators_weight_factor=1 / 3,
            distance_weight=0.5,
            user_friendly_weight=1 / 3,
        )

        electromobility = self.edisgo_obj.electromobility

        total_charging_demand_at_charging_parks = sum(
            cp.charging_processes_df.chargingdemand_kWh.sum()
            for cp in list(electromobility.potential_charging_parks)
            if cp.designated_charging_point_capacity > 0
        )

        total_charging_demand = (
            electromobility.charging_processes_df.chargingdemand_kWh.sum()
        )

        assert round(total_charging_demand_at_charging_parks, 0) == round(
            total_charging_demand, 0
        )

    def test_distribute_private_charging_demand_books_home_capacity(self, monkeypatch):
        """
        The capacity of a home car is booked to the charging park drawn for it,
        so that the capacity weights of later draws see it (#679).

        """
        edisgo_obj = EDisGo(ding0_grid=self.ding0_path)
        electromobility_import.import_electromobility_from_dir(
            edisgo_obj, self.simbev_path, self.tracbev_path
        )

        booked = []
        combine_weights = electromobility_import.combine_weights

        def combine_weights_spy(indices, capacity_df, weights_df):
            booked.append(capacity_df)
            return combine_weights(indices, capacity_df, weights_df)

        monkeypatch.setattr(
            electromobility_import, "combine_weights", combine_weights_spy
        )
        electromobility_import.distribute_private_charging_demand(edisgo_obj)

        processes = edisgo_obj.electromobility.charging_processes_df
        home = processes.loc[
            (processes.use_case == "home") & (processes.chargingdemand_kWh > 0)
        ]
        assert not home.empty
        expected = (
            home.groupby("car_id")
            .agg(
                park=("charging_park_id", "first"),
                capacity=("nominal_charging_capacity_kW", "first"),
            )
            .groupby("park")
            .capacity.sum()
        )
        # all draws update the same DataFrame
        capacity = booked[-1].designated_charging_point_capacity
        pd.testing.assert_series_equal(
            capacity.loc[expected.index],
            expected,
            check_names=False,
            check_index_type=False,
        )

    def test_determine_grid_connection_capacity(self):
        func = electromobility_import.determine_grid_connection_capacity

        # no reduction up to lower_limit
        assert func(0.2) == pytest.approx(0.2)
        assert func(0.3) == pytest.approx(0.3)
        # linear interpolation of the capacity in between
        assert func(0.65) == pytest.approx(0.375)
        # minimum_factor at and above upper_limit
        assert func(1.0) == pytest.approx(0.45)
        assert func(2.0) == pytest.approx(0.9)

        # monotonically non-decreasing (issue #650)
        capacities = [func(p) for p in np.linspace(0.0, 2.0, 201)]
        assert np.all(np.diff(capacities) >= 0)

        # custom parameters
        assert func(
            0.5, lower_limit=0.2, upper_limit=0.8, minimum_factor=0.5
        ) == pytest.approx(0.3)

        # parameters that would make the capacity decrease are rejected
        with pytest.raises(ValueError, match="not monotonic"):
            func(0.5, lower_limit=0.3, upper_limit=1.0, minimum_factor=0.2)

    def test_integrate_charging_parks(self):
        electromobility_import.integrate_charging_parks(self.edisgo_obj)

        electromobility = self.edisgo_obj.electromobility

        topology = self.edisgo_obj.topology

        designated_charging_parks_with_charging_points = len(
            [
                cp
                for cp in list(electromobility.potential_charging_parks)
                if cp.designated_charging_point_capacity > 0 and cp.within_grid
            ]
        )

        integrated_charging_parks = [
            cp
            for cp in list(electromobility.potential_charging_parks)
            if cp.grid is not None
        ]

        assert (
            designated_charging_parks_with_charging_points
            == len(integrated_charging_parks)
            == len(electromobility.integrated_charging_parks_df)
        )

        edisgo_ids_cp = sorted(cp.edisgo_id for cp in integrated_charging_parks)
        edisgo_ids_topology = sorted(topology.charging_points_df.index.tolist())

        assert edisgo_ids_cp == edisgo_ids_topology

    def test_integrate_charging_parks_passes_on_options(self):
        # options of the grid connection must reach the integration of each park
        edisgo_obj = Mock()
        charging_park = Mock(
            id=0,
            designated_charging_point_capacity=0.011,
            within_grid=True,
            use_case="home",
            grid_connection_capacity=0.011,
        )
        edisgo_obj.electromobility.potential_charging_parks = [charging_park]
        electromobility_import.integrate_charging_parks(
            edisgo_obj, connect_to_load_bus=True
        )
        call_kwargs = edisgo_obj.integrate_component_based_on_geolocation.call_args
        assert call_kwargs.kwargs["connect_to_load_bus"] is True

    def test_charging_point_allocation_independent_of_input_order(
        self, monkeypatch, tmp_path
    ):
        """
        The allocation must not depend on the row order of the input data, as
        neither the database nor os.listdir guarantee any order.

        """

        def copy_simbev_dir(name, shuffle):
            path = tmp_path / name
            shutil.copytree(self.simbev_path, path)
            for i, csv in enumerate(sorted(path.rglob("*.csv"))):
                df = pd.read_csv(csv, index_col=0)
                if i == 0:
                    # add a public stop that starts and ends in the same time step as
                    # the driving rows, so it shares car, park start and park end
                    # with them
                    tied = df.loc[df.use_case == "public"].iloc[[0]]
                    tied = tied.assign(
                        park_start_timesteps=0,
                        park_end_timesteps=0,
                        park_time_timesteps=0,
                        chargingdemand_kWh=0.0,
                    )
                    df = pd.concat([df, tied])
                if shuffle:
                    df = df.sample(frac=1, random_state=3)
                df.reset_index(drop=True).to_csv(csv)
            return path

        def allocate(simbev_path):
            edisgo_obj = EDisGo(ding0_grid=self.ding0_path)
            electromobility_import.import_electromobility_from_dir(
                edisgo_obj,
                simbev_path,
                self.tracbev_path,
                mode_parking_times="not_frugal",
            )
            electromobility_import.distribute_charging_demand(edisgo_obj)
            electromobility_import.integrate_charging_parks(edisgo_obj)
            return edisgo_obj

        reference = allocate(copy_simbev_dir("reference", shuffle=False))

        read_gpkg = electromobility_import.read_gpkg_potential_charging_parks

        def read_gpkg_shuffled(*args, **kwargs):
            return read_gpkg(*args, **kwargs).sample(frac=1, random_state=3)

        monkeypatch.setattr(
            electromobility_import,
            "read_gpkg_potential_charging_parks",
            read_gpkg_shuffled,
        )
        result = allocate(copy_simbev_dir("shuffled", shuffle=True))

        pd.testing.assert_frame_equal(
            result.topology.charging_points_df.sort_index(),
            reference.topology.charging_points_df.sort_index(),
        )
        pd.testing.assert_frame_equal(
            result.electromobility.charging_processes_df,
            reference.electromobility.charging_processes_df,
        )

    def test_simbev_config_from_oedb_offline(self, mock_oep_emobility_query):
        database_data = pd.DataFrame(
            {
                "scenario": ["eGon2035"],
                "eta_cp": [0.9],
                "stepsize": [15],
                "start_date": [pd.Timestamp("2035-01-01")],
                "end_date": [pd.Timestamp("2035-12-31")],
            }
        )
        query_mock = mock_oep_emobility_query(
            "_query_simbev_config_from_oedb",
            database_data,
        )

        config_df = electromobility_import.simbev_config_from_oedb(
            engine=None,
            scenario="eGon2035",
        )

        assert len(config_df) == 1
        assert config_df["eta_cp"][0] == 0.9
        assert config_df["stepsize"][0] == 15
        assert config_df["days"][0] == 365
        query_mock.assert_called_once_with(scenario="eGon2035", engine=None)

    @pytest.mark.oep
    def test_query_simbev_config_from_oedb_live(self, oep_engine):
        database_data = electromobility_import._query_simbev_config_from_oedb(
            engine=oep_engine,
            scenario="eGon2035",
        )

        assert len(database_data) == 1
        assert {
            "scenario",
            "eta_cp",
            "stepsize",
            "start_date",
            "end_date",
        }.issubset(database_data.columns)

    def test_potential_charging_parks_from_oedb_offline(
        self,
        mock_oep_emobility_query,
    ):
        edisgo_obj = EDisGo(
            ding0_grid=pytest.ding0_test_network_3_path, legacy_ding0_grids=False
        )
        grid_gdf = mv_grid_gdf(edisgo_obj)
        point_in_grid = grid_gdf.geometry.iat[0].representative_point()
        database_data = gpd.GeoDataFrame(
            {
                "use_case": ["home", "work"],
                "user_centric_weight": [0.25, 0.75],
                "geom": [point_in_grid, point_in_grid],
            },
            geometry="geom",
            crs=grid_gdf.crs,
            index=pd.Index([1, 2], name="cp_id"),
        )
        # Supply different source coordinates so the importer must reproject them.
        database_data = database_data.to_crs(epsg=3857)
        assert database_data.crs != grid_gdf.crs
        query_mock = mock_oep_emobility_query(
            "_query_potential_charging_parks_from_oedb",
            database_data,
        )

        potential_parks_df = electromobility_import.potential_charging_parks_from_oedb(
            edisgo_obj=edisgo_obj,
            engine=None,
        )

        assert len(potential_parks_df) == 2
        assert potential_parks_df.crs == grid_gdf.crs
        # Check coordinates as well as CRS metadata (relabeling alone is not enough).
        np.testing.assert_allclose(
            potential_parks_df.geom.x, point_in_grid.x, rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            potential_parks_df.geom.y, point_in_grid.y, rtol=0, atol=1e-8
        )
        assert (potential_parks_df.ags == 0).all()
        assert all(potential_parks_df.geom.iloc[0].within(grid_gdf.geometry))
        assert all(potential_parks_df.geom.iloc[1].within(grid_gdf.geometry))
        query_mock.assert_called_once_with(edisgo_obj=edisgo_obj, engine=None)

    @pytest.mark.oep
    def test_query_potential_charging_parks_from_oedb_live(self, oep_engine):
        edisgo_obj = EDisGo(
            ding0_grid=pytest.ding0_test_network_3_path, legacy_ding0_grids=False
        )
        database_data = (
            electromobility_import._query_potential_charging_parks_from_oedb(
                edisgo_obj=edisgo_obj,
                engine=oep_engine,
                limit=2,
            )
        )

        assert 0 < len(database_data) <= 2
        assert {"use_case", "user_centric_weight", "geom"}.issubset(
            database_data.columns
        )
        assert database_data.geom.notna().all()

    def test_charging_processes_from_oedb_offline(
        self,
        mock_oep_emobility_query,
    ):
        edisgo_obj = EDisGo(
            ding0_grid=pytest.ding0_test_network_3_path, legacy_ding0_grids=False
        )
        pool = Counter({10: 2, 20: 1})
        database_data = pd.DataFrame(
            {
                "car_id": [10, 10, 20],
                "use_case": ["home", "work", "public"],
                "destination": ["6_home", "0_work", "public"],
                "nominal_charging_capacity_kW": [11.0, 11.0, 22.0],
                "grid_charging_capacity_kW": [11.0, 11.0, 22.0],
                "chargingdemand_kWh": [10.0, 20.0, 30.0],
                "park_start_timesteps": [1, 5, 2],
                "park_end_timesteps": [4, 8, 3],
            }
        )
        query_mock = mock_oep_emobility_query(
            "_query_charging_processes_from_oedb",
            (pool, database_data),
        )

        charging_processes_df = electromobility_import.charging_processes_from_oedb(
            edisgo_obj=edisgo_obj,
            engine=None,
            scenario="eGon2035",
        )

        assert len(charging_processes_df.car_id.unique()) == 3
        assert len(charging_processes_df) == 5
        assert charging_processes_df.car_id.value_counts().to_dict() == {
            0: 2,
            1: 2,
            2: 1,
        }
        assert charging_processes_df[
            charging_processes_df.chargingdemand_kWh == 0
        ].empty
        assert np.isclose(charging_processes_df.chargingdemand_kWh.sum(), 90.0)
        assert charging_processes_df.park_start_timesteps.min() == 0
        assert (
            charging_processes_df.park_time_timesteps
            == charging_processes_df.park_end_timesteps
            - charging_processes_df.park_start_timesteps
            + 1
        ).all()
        query_mock.assert_called_once_with(
            edisgo_obj=edisgo_obj,
            engine=None,
            scenario="eGon2035",
            mode_parking_times="frugal",
        )

    @pytest.mark.oep
    def test_query_charging_processes_from_oedb_live(self, oep_engine):
        edisgo_obj = EDisGo(
            ding0_grid=pytest.ding0_test_network_3_path, legacy_ding0_grids=False
        )
        pool, database_data = (
            electromobility_import._query_charging_processes_from_oedb(
                edisgo_obj=edisgo_obj,
                engine=oep_engine,
                scenario="eGon2035",
                mode_parking_times="frugal",
                pool_limit=1,
                trip_limit=2,
            )
        )

        assert len(pool) == 1
        assert 0 < len(database_data) <= 2
        assert {
            "car_id",
            "use_case",
            "destination",
            "nominal_charging_capacity_kW",
            "grid_charging_capacity_kW",
            "chargingdemand_kWh",
            "park_start_timesteps",
            "park_end_timesteps",
        }.issubset(database_data.columns)
        assert (database_data.chargingdemand_kWh > 0).all()


class TestRegonElectromobilityImport:
    """Import of reGon electromobility data with mocked database queries."""

    @staticmethod
    def _locations():
        # location_id: use_case, charging_points, kW, voltage_level, x, y
        data = {
            # depot in grid, unchanged (1 x 150 kW = 0.15 MW)
            146786: ("depot", 1, 150, 7, 10.104419, 52.313411),
            # depot in grid, capacity changed (2 x 150 kW = 0.3 MW instead of 0.15)
            146787: ("depot", 2, 150, 7, 10.103120, 52.312912),
            # two home locations at building 35409053 (home charging point in grid)
            # are aggregated to 22 kW instead of 11 kW
            900001: ("home_detached", 1, 11, 7, 10.107844, 52.295238),
            900002: ("home_apartment", 1, 11, 7, 10.107845, 52.295239),
            # home location at building 35398303 without charging point -> new
            900003: ("home_detached", 1, 11, 7, 10.103211, 52.313392),
            # new public charging location
            900004: ("street", 2, 22, 7, 10.104500, 52.313500),
            # home location about 10 km away from any building -> own charging park
            900005: ("home_detached", 1, 11, 7, 10.103211, 52.403392),
        }
        df = pd.DataFrame.from_dict(
            data,
            orient="index",
            columns=[
                "use_case",
                "charging_points",
                "average_charging_capacity",
                "voltage_level",
                "x",
                "y",
            ],
        ).rename_axis("location_id")
        return gpd.GeoDataFrame(
            df.drop(columns=["x", "y"]),
            geometry=gpd.points_from_xy(df.x, df.y),
            crs="EPSG:4326",
        ).to_crs("EPSG:3035")  # CRS of the charging locations in the database

    @staticmethod
    def _processes(scenario, engine, location_ids, mode_parking_times="frugal"):
        return pd.DataFrame(
            {
                "location_id": [146786, 900001, 900002, 900004],
                "car_id": [1, 2, 3, 4],
                "use_case": ["depot", "home_detached", "home_apartment", "street"],
                "destination": ["depot", "home", "home", "street"],
                "nominal_charging_capacity_kW": [150.0, 11.0, 11.0, 22.0],
                "grid_charging_capacity_kW": [150.0, 11.0, 11.0, 22.0],
                "chargingdemand_kWh": [100.0, 10.0, 5.0, 20.0],
                "park_start_timesteps": [10, 20, 30, 40],
                "park_end_timesteps": [15, 30, 35, 45],
            }
        )

    @staticmethod
    def _simbev_config(scenario, engine):
        return {
            "config": {
                "basic": {
                    "eta_cp": "0.9",
                    "stepsize": "15",
                    "start_date": "2011-01-01",
                    "end_date": "2011-12-31",
                    "soc_min": "0.1",
                }
            }
        }

    def _import(self, monkeypatch):
        monkeypatch.setattr(
            electromobility_import,
            "_query_regon_charging_locations",
            lambda edisgo_obj, scenario, engine: self._locations(),
        )
        monkeypatch.setattr(
            electromobility_import,
            "_query_regon_charging_processes",
            self._processes,
        )
        monkeypatch.setattr(
            electromobility_import, "_query_regon_simbev_config", self._simbev_config
        )
        edisgo_obj = EDisGo(
            ding0_grid=pytest.ding0_test_network_5_path, legacy_ding0_grids=False
        )
        # bus depot as added by ding0, which is not part of the reGon charging
        # locations and is therefore kept
        edisgo_obj.topology.add_load(
            bus="BranchTee_mvgd_35792_lvgd_1222580000_building_35398303",
            type="charging_point",
            p_set=0.5,
            sector="hpc",
            source_id="bus_depot_1",
        )
        cps_before = edisgo_obj.topology.charging_points_df.copy()
        edisgo_obj.import_electromobility(
            data_source="oedb", scenario="reGon2037", engine=Mock()
        )
        return edisgo_obj, cps_before

    def test_import_electromobility_from_regon(self, monkeypatch):
        edisgo_obj, cps_before = self._import(monkeypatch)
        cps = edisgo_obj.topology.charging_points_df
        parks = edisgo_obj.electromobility.integrated_charging_parks_df.edisgo_id

        # charging points in grid and scenario keep name and grid connection
        depot_1 = "Load_mvgd_35792_lvgd_1222580000_charging_point_1"
        depot_2 = "Load_mvgd_35792_lvgd_1222580000_charging_point_2"
        home = "Load_mvgd_35792_lvgd_1228760000_11_charging_point"
        assert parks[146786] == depot_1
        assert parks[146787] == depot_2
        assert parks[900001] == home
        assert cps.loc[[depot_1, depot_2, home], "bus"].equals(
            cps_before.loc[[depot_1, depot_2, home], "bus"]
        )
        assert cps.at[depot_1, "p_set"] == pytest.approx(0.15)
        assert cps.at[depot_2, "p_set"] == pytest.approx(0.3)
        assert cps.at[home, "p_set"] == pytest.approx(0.022)

        # bus depot is kept
        bus_depot = cps_before.index[cps_before.source_id == "bus_depot_1"][0]
        assert cps.at[bus_depot, "p_set"] == pytest.approx(0.5)

        # charging points not in scenario are removed
        removed = set(cps_before.index) - {depot_1, depot_2, home, bus_depot}
        assert len(removed) == 7
        assert not removed & set(cps.index)

        # new charging parks are integrated
        assert parks.index.dtype == "int64"
        assert len(parks) == 6
        assert len(cps) == 7
        new_home = cps.loc[parks[900003]]
        assert new_home.sector == "home"
        assert new_home.building_id == 35398303
        assert new_home.bus == "BranchTee_mvgd_35792_lvgd_1222580000_building_35398303"
        street = cps.loc[parks[900004]]
        assert street.sector == "public"
        assert street.use_case == "street"
        assert street.source_id == "charging_location_900004"
        assert street.p_set == pytest.approx(0.044)
        # home location too far away from buildings is not assigned to a building
        far_home = cps.loc[parks[900005]]
        assert pd.isna(far_home.building_id)
        assert far_home.source_id == "charging_location_900005"
        edisgo_obj.topology.check_integrity()

    def test_charging_processes_and_config_from_regon(self, monkeypatch):
        edisgo_obj, _ = self._import(monkeypatch)
        em = edisgo_obj.electromobility

        processes = em.charging_processes_df.set_index("car_id")
        # home locations of the same building belong to the same charging park
        assert processes.charging_park_id.to_dict() == {
            1: 146786,
            2: 900001,
            3: 900001,
            4: 900004,
        }
        assert processes.use_case.to_dict() == {
            1: "work",
            2: "home",
            3: "home",
            4: "public",
        }
        assert (processes.park_time_timesteps == [6, 11, 6, 6]).all()
        assert set(em.potential_charging_parks_gdf.index) == set(
            em.integrated_charging_parks_df.index
        )
        assert em.eta_charging_points == 0.9
        assert em.stepsize == 15
        assert em.simulated_days == 365

    def test_import_electromobility_from_regon_invalid_scenario(self):
        with pytest.raises(ValueError, match="not a reGon scenario"):
            electromobility_import.import_electromobility_from_regon(
                Mock(), scenario="eGon2035", engine=Mock()
            )


class TestRegonHgvImport:
    """Import of reGon HGV charging sites with mocked database queries."""

    @staticmethod
    def _sites(edisgo_obj, scenario, engine):
        # site_id: location_type, voltage_level, p_set, N2, N3, N3S, day, night, x, y
        data = {
            1: ("depot", 5, 0.5, 100.0, 200.0, 300.0, np.nan, np.nan, 10.1045, 52.3135),
            2: ("highway", 4, 2.0, np.nan, np.nan, np.nan, 500.0, 1e3, 10.105, 52.31),
        }
        df = pd.DataFrame.from_dict(
            data,
            orient="index",
            columns=[
                "location_type",
                "voltage_level",
                "p_set_aggregated_mw",
                "el_demand_N2_mwh",
                "el_demand_N3_mwh",
                "el_demand_N3S_mwh",
                "el_demand_day_mwh",
                "el_demand_night_mwh",
                "x",
                "y",
            ],
        ).rename_axis("site_id")
        return gpd.GeoDataFrame(
            df.drop(columns=["x", "y"]),
            geometry=gpd.points_from_xy(df.x, df.y),
            crs="EPSG:4326",
        ).to_crs("EPSG:3035")

    @staticmethod
    def _profiles(scenario, engine):
        # constant profiles, except for highway at night, which is only charged in
        # the first time step
        profiles = pd.DataFrame(
            1 / 8760,
            index=range(8760),
            columns=[
                "hgv_depot_n2",
                "hgv_depot_n3",
                "hgv_depot_n3s",
                "hgv_highway_day",
                "hgv_highway_night",
            ],
        )
        profiles["hgv_highway_night"] = 0.0
        profiles.loc[0, "hgv_highway_night"] = 1.0
        return profiles

    def test_import_hgv_charging_from_regon(self, monkeypatch):
        monkeypatch.setattr(
            electromobility_import, "_query_regon_hgv_charging_sites", self._sites
        )
        monkeypatch.setattr(
            electromobility_import, "_query_regon_hgv_profiles", self._profiles
        )
        edisgo_obj = EDisGo(
            ding0_grid=pytest.ding0_test_network_5_path, legacy_ding0_grids=False
        )
        names = electromobility_import.import_hgv_charging_from_regon(
            edisgo_obj, scenario="reGon2037", engine=Mock()
        )
        cps = edisgo_obj.topology.charging_points_df.loc[names]

        assert len(names) == 2
        assert (cps.sector == "hpc").all()
        assert cps.source_id.tolist() == [
            "hgv_charging_site_1",
            "hgv_charging_site_2",
        ]
        assert cps.use_case.tolist() == ["hgv_depot", "hgv_highway"]
        assert cps.p_set.tolist() == pytest.approx([0.5, 2.0])
        # site in voltage level 4 is connected to the MV station
        line = edisgo_obj.topology.lines_df[
            edisgo_obj.topology.lines_df.bus1 == cps.bus.iloc[1]
        ]
        assert line.bus0.iloc[0] == edisgo_obj.topology.mv_grid.station.index[0]

        # time series: annual demand times profile
        ts = edisgo_obj.timeseries.loads_active_power.loc[:, names]
        assert len(ts) == 8760
        assert ts.iloc[:, 0].sum() == pytest.approx(600.0)
        assert ts.iloc[:, 0].max() == pytest.approx(600.0 / 8760)
        assert ts.iloc[0, 1] == pytest.approx(500.0 / 8760 + 1000.0)
        assert ts.iloc[1, 1] == pytest.approx(500.0 / 8760)
        assert (edisgo_obj.timeseries.loads_reactive_power.loc[:, names] == 0).all(
            axis=None
        )

        # HGV charging points work with the worst case analysis and power flow
        edisgo_obj.set_time_series_worst_case_analysis()
        edisgo_obj.analyze()
        assert not edisgo_obj.results.v_res.isna().any(axis=None)
        edisgo_obj.topology.check_integrity()

    def test_import_hgv_charging_from_regon_invalid_scenario(self):
        with pytest.raises(ValueError, match="not a reGon scenario"):
            electromobility_import.import_hgv_charging_from_regon(
                Mock(), scenario="eGon2035", engine=Mock()
            )
