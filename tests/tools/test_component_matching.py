import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from shapely.geometry import Point

from edisgo.tools.component_matching import match_components

# reference point in EPSG:3035 (m); offsets below are in m
X0, Y0 = 4321000.0, 3210000.0


def _gdf(rows, index, crs=3035):
    """rows: list of (dx, dy, p_nom, type, source_id)"""
    return gpd.GeoDataFrame(
        {
            "p_nom": [r[2] for r in rows],
            "type": [r[3] for r in rows],
            "source_id": [r[4] for r in rows],
        },
        geometry=[Point(X0 + r[0], Y0 + r[1]) for r in rows],
        index=index,
        crs=crs,
    )


def _status(result):
    """Maps (existing, new) to status for easy assertions."""
    return {
        (
            None if pd.isna(r.existing) else r.existing,
            None if pd.isna(r.new) else r.new,
        ): r.status
        for r in result.itertuples()
    }


class TestMatchComponents:
    def test_match_by_id(self):
        existing = _gdf(
            [
                (0, 0, 1.0, "solar", "A"),
                (0, 0, 2.0, "solar", "B"),
                (0, 0, 3.0, "solar", "C"),
            ],
            ["gen_a", "gen_b", "gen_c"],
        )
        new = _gdf(
            [
                (500, 0, 1.0, "solar", "A"),  # same ID, same power, far away
                (0, 0, 2.5, "solar", "B"),  # same ID, power increased
                (0, 0, 4.0, "solar", "D"),  # new ID
            ],
            [10, 11, 12],
        )

        result = match_components(existing, new, id_col="source_id")

        assert _status(result) == {
            ("gen_a", 10): "unchanged",
            ("gen_b", 11): "capacity_changed",
            ("gen_c", None): "removed",
            (None, 12): "new",
        }
        assert (result.dropna(subset=["existing", "new"]).matched_by == "id").all()
        changed = result[result.status == "capacity_changed"].iloc[0]
        assert changed.p_existing == 2.0
        assert changed.p_new == 2.5

    def test_match_by_location(self):
        existing = _gdf(
            [
                (0, 0, 1.0, "solar", None),
                (1000, 0, 2.0, "solar", None),
                (5000, 0, 3.0, "solar", None),
            ],
            ["gen_a", "gen_b", "gen_c"],
        )
        new = _gdf(
            [
                (30, 40, 1.0, "solar", None),  # 50 m from gen_a
                (1000, 20, 2.2, "solar", None),  # 20 m from gen_b
                (5000, 60, 3.0, "solar", None),  # 60 m from gen_c
            ],
            [10, 11, 12],
        )

        result = match_components(existing, new, max_distance=50)

        assert _status(result) == {
            ("gen_a", 10): "replaced",
            ("gen_b", 11): "replaced",
            ("gen_c", None): "removed",
            (None, 12): "new",
        }
        located = result.set_index("existing").loc[["gen_a", "gen_b"]]
        assert (located.matched_by == "location").all()
        assert np.allclose(located.distance, [50.0, 20.0])
        assert np.allclose(located.p_existing, [1.0, 2.0])
        assert np.allclose(located.p_new, [1.0, 2.2])

    def test_id_before_location(self):
        # gen_a is close to new 11, but its ID belongs to new 10 far away
        existing = _gdf(
            [(0, 0, 1.0, "solar", "A"), (100, 0, 1.0, "solar", None)],
            ["gen_a", "gen_b"],
        )
        new = _gdf(
            [(5000, 0, 1.0, "solar", "A"), (10, 0, 1.0, "solar", None)],
            [10, 11],
        )

        result = match_components(existing, new, id_col="source_id", max_distance=200)

        by_existing = result.set_index("existing")
        assert by_existing.at["gen_a", "new"] == 10
        assert by_existing.at["gen_a", "matched_by"] == "id"
        assert by_existing.at["gen_b", "new"] == 11
        assert by_existing.at["gen_b", "matched_by"] == "location"
        assert by_existing.at["gen_a", "status"] == "unchanged"
        assert by_existing.at["gen_b", "status"] == "replaced"

    def test_location_one_to_one_nearest_first(self):
        # both existing components are within reach of both new ones; the
        # closest pair is assigned first, the other pair takes what is left
        existing = _gdf(
            [(0, 0, 1.0, "solar", None), (40, 0, 1.0, "solar", None)],
            ["gen_a", "gen_b"],
        )
        new = _gdf(
            [(35, 0, 1.0, "solar", None), (-10, 0, 1.0, "solar", None)],
            [10, 11],
        )

        result = match_components(existing, new, max_distance=50)

        by_existing = result.set_index("existing")
        assert by_existing.at["gen_b", "new"] == 10  # 5 m
        assert by_existing.at["gen_a", "new"] == 11  # 10 m
        assert (result.status == "replaced").all()

    def test_type_must_match(self):
        existing = _gdf(
            [(0, 0, 1.0, "solar", "A"), (1000, 0, 1.0, "wind", None)],
            ["gen_a", "gen_b"],
        )
        new = _gdf(
            [(0, 0, 1.0, "wind", "A"), (1000, 0, 1.0, "solar", None)],
            [10, 11],
        )

        result = match_components(
            existing, new, id_col="source_id", type_col="type", max_distance=50
        )

        assert set(result.status) == {"removed", "new"}
        assert len(result) == 4

    def test_geographic_crs(self):
        # 0.0005 degrees latitude are about 56 m
        existing = gpd.GeoDataFrame(
            {"p_nom": [1.0]}, geometry=[Point(10.0, 50.0)], index=["gen_a"], crs=4326
        )
        new = gpd.GeoDataFrame(
            {"p_nom": [1.0]}, geometry=[Point(10.0, 50.0005)], index=[10], crs=4326
        )

        assert (
            match_components(existing, new, max_distance=60).status == "replaced"
        ).all()
        assert set(match_components(existing, new, max_distance=50).status) == {
            "removed",
            "new",
        }

    def test_tolerance(self):
        existing = pd.DataFrame({"p_nom": [1.0], "source_id": ["A"]}, index=["gen_a"])
        new = pd.DataFrame({"p_nom": [1.0 + 1e-8], "source_id": ["A"]}, index=[10])

        assert match_components(existing, new, id_col="source_id").status.iat[0] == (
            "unchanged"
        )
        assert (
            match_components(existing, new, id_col="source_id", atol=1e-9).status.iat[0]
            == "capacity_changed"
        )

    def test_no_matching_criteria(self):
        # without ID and distance nothing is matched
        existing = pd.DataFrame({"p_nom": [1.0]}, index=["gen_a"])
        new = pd.DataFrame({"p_nom": [1.0]}, index=[10])

        result = match_components(existing, new)

        assert _status(result) == {("gen_a", None): "removed", (None, 10): "new"}

    def test_empty(self):
        existing = pd.DataFrame({"p_nom": pd.Series(dtype=float)})
        new = pd.DataFrame({"p_nom": [1.0]}, index=[10])

        assert _status(match_components(existing, new)) == {(None, 10): "new"}
        assert match_components(new.iloc[:0], existing).empty

    def test_errors(self):
        existing = pd.DataFrame(
            {"p_nom": [1.0, 2.0], "source_id": ["A", "A"]}, index=["gen_a", "gen_b"]
        )
        new = pd.DataFrame({"p_nom": [1.0], "source_id": ["A"]}, index=[10])

        with pytest.raises(ValueError, match="not unique"):
            match_components(existing, new, id_col="source_id")
        with pytest.raises(ValueError, match="missing columns"):
            match_components(existing, new, id_col="building_id")
        # matching by location needs geometries
        with pytest.raises(ValueError, match="GeoDataFrame"):
            match_components(existing.iloc[:1], new, max_distance=50)
