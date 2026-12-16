import shutil

from types import SimpleNamespace

import pandas as pd
import pytest
import shapely

from edisgo.io import ding0_import
from edisgo.network.grids import MVGrid
from edisgo.network.topology import Topology


class TestImportFromDing0:
    @classmethod
    def setup_class(self):
        self.topology = Topology()

    def test_import_ding0_grid(self):
        """Test successful import of ding0 network."""

        ding0_import.import_ding0_grid(pytest.ding0_test_network_path, self)

        # buses, generators, loads, lines, transformers dataframes
        # check number of imported components
        assert self.topology.buses_df.shape[0] == 142
        assert self.topology.generators_df.shape[0] == 28
        assert self.topology.loads_df.shape[0] == 50
        assert self.topology.lines_df.shape[0] == 131
        assert self.topology.transformers_df.shape[0] == 14
        assert self.topology.transformers_hvmv_df.shape[0] == 1
        assert self.topology.switches_df.shape[0] == 2
        assert self.topology.storage_units_df.shape[0] == 1
        assert self.topology.storage_units_df.building_id.isna().all()
        assert self.topology.storage_units_df.source_id.isna().all()
        assert self.topology.storage_units_df.type.isna().all()
        assert self.topology.loads_df.source_id.isna().all()
        assert self.topology.loads_df.use_case.isna().all()

        # grid district
        assert self.topology.grid_district["population"] == 23358
        assert isinstance(self.topology.grid_district["geom"], shapely.geometry.Polygon)

        # grids
        assert isinstance(self.topology.mv_grid, MVGrid)
        lv_grid = self.topology.get_lv_grid(3)
        assert len(lv_grid.buses_df) == 9

    def test_path_error(self):
        """Test catching error when path to network does not exist."""
        msg = "Directory wrong_directory does not exist."
        with pytest.raises(AssertionError, match=msg):
            ding0_import.import_ding0_grid("wrong_directory", self.topology)

    def test_transformer_buses(self):
        ding0_import.import_ding0_grid(pytest.ding0_test_network_path, self)
        assert (
            self.topology.buses_df.loc[self.topology.transformers_df.bus1].v_nom.values
            < self.topology.buses_df.loc[
                self.topology.transformers_df.bus0
            ].v_nom.values
        ).all()
        self.topology.transformers_df.loc["LVStation_7_transformer_1", "bus0"] = (
            "Bus_secondary_LVStation_7"
        )
        self.topology.transformers_df.loc["LVStation_7_transformer_1", "bus1"] = (
            "Bus_primary_LVStation_7"
        )
        with pytest.raises(AssertionError):
            assert (
                self.topology.buses_df.reindex(
                    index=self.topology.transformers_df.bus1
                ).v_nom.values
                < self.topology.buses_df.reindex(
                    index=self.topology.transformers_df.bus0
                ).v_nom.values
            ).all()

    @pytest.mark.parametrize(
        "case",
        ["slack_only", "no_generators", "missing_source_id", "source_id", "gens_id"],
    )
    def test_new_grid_generator_schema(self, tmp_path, case):
        """Keep the generator schema without inventing generators or source IDs."""
        path = tmp_path / "grid"
        shutil.copytree(pytest.ding0_test_network_3_path, path)
        generators = pd.read_csv(path / "generators.csv", index_col=0)
        if case == "slack_only":
            generators = generators.loc[generators.control == "Slack"].drop(
                columns="gens_id"
            )
        elif case == "no_generators":
            generators = generators.iloc[:0].drop(
                columns=["gens_id", "weather_cell_id", "subtype"]
            )
        elif case == "missing_source_id":
            generators = generators.drop(columns="gens_id")
        elif case == "source_id":
            generators = generators.rename(columns={"gens_id": "source_id"})
        generators.to_csv(path / "generators.csv")

        obj = SimpleNamespace(topology=Topology())
        expected_columns = obj.topology.generators_df.columns.tolist()
        if case == "missing_source_id":
            # Keep validation unchanged for nonempty generator tables.
            with pytest.raises(KeyError, match="source_id"):
                ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)
            return
        ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)

        actual = obj.topology.generators_df
        expected = generators.loc[generators.control != "Slack"]
        assert actual.columns.tolist() == expected_columns
        assert set(actual.index) == set(expected.index)
        assert not (actual.control == "Slack").any()
        if case in ("slack_only", "no_generators"):
            assert actual.shape == (0, len(expected_columns))
        else:
            source_column = "gens_id" if case == "gens_id" else "source_id"
            pd.testing.assert_series_equal(
                actual.source_id,
                expected.loc[actual.index, source_column],
                check_names=False,
            )
        for column in ("bus", "p_nom", "type"):
            pd.testing.assert_series_equal(
                actual[column],
                expected.loc[actual.index, column],
                check_names=False,
                check_dtype=False,
            )

    @pytest.mark.parametrize(
        "case", ["no_loads", "missing_number_households", "complete"]
    )
    def test_new_grid_load_schema(self, tmp_path, case):
        """Keep empty load schemas without relaxing checks for populated tables."""
        path = tmp_path / "grid"
        shutil.copytree(pytest.ding0_test_network_3_path, path)
        loads = pd.read_csv(path / "loads.csv", index_col=0)
        if case == "no_loads":
            loads = loads.iloc[:0].drop(columns=["number_households", "type"])
        elif case == "missing_number_households":
            loads = loads.drop(columns="number_households")
        loads.to_csv(path / "loads.csv")

        obj = SimpleNamespace(topology=Topology())
        expected_columns = obj.topology.loads_df.columns.tolist()
        if case == "missing_number_households":
            with pytest.raises(KeyError, match="number_households"):
                ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)
            return
        ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)

        actual = obj.topology.loads_df
        assert actual.columns.tolist() == expected_columns
        if case == "no_loads":
            assert actual.shape == (0, len(expected_columns))
        else:
            loads["source_id"] = None
            loads["use_case"] = None
            pd.testing.assert_frame_equal(
                actual, loads.loc[actual.index, expected_columns], check_names=False
            )
            assert set(actual.index) == set(loads.index)

    @pytest.mark.parametrize("case", ["with_ids", "missing_ids", "empty", "absent"])
    def test_storage_building_ids(self, tmp_path, case):
        """Preserve building associations while supporting unassociated storage."""
        path = tmp_path / "grid"
        shutil.copytree(pytest.ding0_test_network_3_path, path)
        loads = pd.read_csv(path / "loads.csv", index_col=0)
        storage = pd.DataFrame(
            {
                "bus": loads.bus.iloc[:3].to_list(),
                "control": "PQ",
                "p_nom": [0.005, 0.01, 1.0],
                "max_hours": [2.0, 4.0, 1.0],
                "efficiency_store": [0.9, 0.95, 1.0],
                "efficiency_dispatch": [0.9, 0.95, 1.0],
                "building_id": [
                    loads.building_id.iloc[0],
                    loads.building_id.iloc[1],
                    None,
                ],
            },
            index=["home_storage_1", "home_storage_2", "large_storage"],
        )
        if case in ("missing_ids", "empty"):
            storage = storage.drop(columns="building_id")
        if case in ("empty", "absent"):
            storage = storage.iloc[:0]
        if case != "absent":
            storage.to_csv(path / "storage_units.csv")

        obj = SimpleNamespace(topology=Topology())
        ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)

        actual = obj.topology.storage_units_df
        assert "building_id" in actual.columns
        assert set(actual.index) == set(storage.index)
        if not storage.empty:
            for column in storage.columns:
                pd.testing.assert_series_equal(
                    actual[column],
                    storage.loc[actual.index, column],
                    check_names=False,
                    check_dtype=False,
                )
        if case == "with_ids":
            exported = tmp_path / "exported"
            obj.topology.to_csv(exported)
            restored = SimpleNamespace(topology=Topology())
            restored.topology.from_csv(exported, restored)
            pd.testing.assert_series_equal(
                actual.building_id,
                restored.topology.storage_units_df.building_id,
                check_names=False,
            )
        else:
            assert actual.building_id.isna().all()

    @pytest.mark.parametrize("case", ["provided", "missing", "empty"])
    def test_load_use_cases(self, tmp_path, case):
        """Keep detailed use cases independently of the broader charging sector."""
        path = tmp_path / "grid"
        shutil.copytree(pytest.ding0_test_network_3_path, path)
        loads = pd.read_csv(path / "loads.csv", index_col=0).iloc[:3].copy()
        loads["type"] = "charging_point"
        loads["sector"] = ["hpc", "hpc", "home"]
        loads["source_id"] = ["charger_1", "charger_2", "charger_3"]
        if case == "provided":
            loads["use_case"] = ["bus_depot", "urban_fast", None]
        elif case == "empty":
            loads = loads.iloc[:0]
        loads.to_csv(path / "loads.csv")

        obj = SimpleNamespace(topology=Topology())
        ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)
        actual = obj.topology.loads_df
        assert "use_case" in actual.columns
        assert set(actual.index) == set(loads.index)
        if loads.empty:
            return
        for column in ("sector", "source_id"):
            pd.testing.assert_series_equal(
                actual[column], loads.loc[actual.index, column], check_names=False
            )
        if case == "provided":
            pd.testing.assert_series_equal(
                actual.use_case,
                loads.loc[actual.index, "use_case"].fillna(float("nan")),
                check_names=False,
            )
            exported = tmp_path / "exported"
            obj.topology.to_csv(exported)
            restored = SimpleNamespace(topology=Topology())
            restored.topology.from_csv(exported, restored)
            pd.testing.assert_series_equal(
                actual.use_case, restored.topology.loads_df.use_case, check_names=False
            )
        else:
            assert actual.use_case.isna().all()

    @pytest.mark.parametrize("case", ["provided", "missing", "empty", "absent"])
    def test_storage_types(self, tmp_path, case):
        """Preserve storage categories and support exports without type metadata."""
        path = tmp_path / "grid"
        shutil.copytree(pytest.ding0_test_network_3_path, path)
        loads = pd.read_csv(path / "loads.csv", index_col=0)
        storage = pd.DataFrame(
            {
                "bus": loads.bus.iloc[:3].to_list(),
                "control": "PQ",
                "p_nom": [0.005, 1.0, 0.01],
                "max_hours": [2.0, 1.0, 4.0],
            },
            index=["home_storage", "large_storage", "untyped_storage"],
        )
        if case == "provided":
            storage["type"] = ["home_storage", "large_storage", None]
        elif case in ("empty", "absent"):
            storage = storage.iloc[:0]
        if case != "absent":
            storage.to_csv(path / "storage_units.csv")

        obj = SimpleNamespace(topology=Topology())
        ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)
        actual = obj.topology.storage_units_df
        assert "type" in actual.columns
        assert set(actual.index) == set(storage.index)
        if not storage.empty:
            for column in storage.columns:
                pd.testing.assert_series_equal(
                    actual[column].fillna(float("nan")),
                    storage.loc[actual.index, column].fillna(float("nan")),
                    check_names=False,
                    check_dtype=False,
                )
        if case == "provided":
            exported = tmp_path / "exported"
            obj.topology.to_csv(exported)
            restored = SimpleNamespace(topology=Topology())
            restored.topology.from_csv(exported, restored)
            pd.testing.assert_series_equal(
                actual.type.fillna(float("nan")),
                restored.topology.storage_units_df.type,
                check_names=False,
            )
        else:
            assert actual.type.isna().all()

    @pytest.mark.parametrize("table", ["loads", "storage_units"])
    @pytest.mark.parametrize("case", ["provided", "numeric", "missing", "empty"])
    def test_optional_source_ids(self, tmp_path, table, case):
        """Keep source identifiers without requiring them in older exports."""
        path = tmp_path / "grid"
        shutil.copytree(pytest.ding0_test_network_3_path, path)
        loads = pd.read_csv(path / "loads.csv", index_col=0)
        if table == "loads":
            source = loads.iloc[:3].copy()
        else:
            source = pd.DataFrame(
                {
                    "bus": loads.bus.iloc[:3].to_list(),
                    "control": "PQ",
                    "p_nom": [0.005, 0.01, 1.0],
                    "max_hours": [2.0, 4.0, 1.0],
                },
                index=["storage_1", "storage_2", "storage_3"],
            )
        if case in ("provided", "numeric"):
            source["source_id"] = (
                ["source_001", None, "source_002"]
                if case == "provided"
                else [101, None, 203]
            )
        if case == "empty":
            source = source.iloc[:0]
        source.to_csv(path / f"{table}.csv")

        obj = SimpleNamespace(topology=Topology())
        ding0_import.import_ding0_grid(str(path), obj, legacy_ding0_grids=False)
        actual = getattr(obj.topology, f"{table}_df")
        assert "source_id" in actual.columns
        assert set(actual.index) == set(source.index)
        for column in source.columns:
            if not source.empty:
                pd.testing.assert_series_equal(
                    actual[column],
                    source.loc[actual.index, column].fillna(float("nan")),
                    check_names=False,
                    check_dtype=False,
                )
        if case in ("provided", "numeric"):
            exported = tmp_path / "exported"
            obj.topology.to_csv(exported)
            restored = SimpleNamespace(topology=Topology())
            restored.topology.from_csv(exported, restored)
            pd.testing.assert_series_equal(
                actual.source_id,
                getattr(restored.topology, f"{table}_df").source_id,
                check_names=False,
                check_dtype=False,
            )
        else:
            assert actual.source_id.isna().all()
