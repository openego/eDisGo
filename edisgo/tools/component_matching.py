# This file is part of eDisGo (Electrical Distribution Grid Optimization),
# a Python package for analyzing flexibility options in distribution grids.
#
# Copyright (c) Reiner Lemoine Institut gGmbH
# Contributors are listed in the version control history:
# https://github.com/openego/eDisGo/
#
# Documentation: https://edisgo.readthedocs.io/
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Matching of grid components between two scenarios.

When a grid is updated from one scenario to another (e.g. from ``status2024`` to
``reGon2037``), every component of a type falls into one of five cases:

* ``"unchanged"``: the component exists in both scenarios (same ID) with the same
  nominal power,
* ``"capacity_changed"``: the component exists in both scenarios (same ID) but its
  nominal power changed,
* ``"replaced"``: the component in the grid was replaced by a component with a
  different (or no) ID at the same location,
* ``"removed"``: the component exists in the grid but not in the new scenario,
* ``"new"``: the component exists in the new scenario but not in the grid.

:func:`match_components` determines these cases. It only classifies components
and does not change the grid, so that each import function can decide how to
apply the result.

"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

#: Metric coordinate reference system used to measure distances (ETRS89-LAEA).
DISTANCE_CRS = 3035

STATUS_UNCHANGED = "unchanged"
STATUS_CAPACITY_CHANGED = "capacity_changed"
STATUS_REPLACED = "replaced"
STATUS_REMOVED = "removed"
STATUS_NEW = "new"


def match_components(
    existing: pd.DataFrame,
    new: pd.DataFrame,
    id_col: str | None = None,
    type_col: str | None = None,
    max_distance: float | None = None,
    p_col: str = "p_nom",
    atol: float = 1e-6,
) -> pd.DataFrame:
    """
    Matches components in the grid with components of a new scenario.

    Components are matched one-to-one in two steps:

    1. By ID: if `id_col` is given, components with the same ID are matched.
    2. By location: if `max_distance` is given, components not matched by ID are
       matched to the nearest component of the other set within `max_distance`.
       Pairs are assigned in order of increasing distance, so each component is
       matched at most once.

    If `type_col` is given, only components of the same type are matched.

    Components matched by ID are the same component in both scenarios and get the
    status "unchanged" or "capacity_changed", depending on their nominal power.
    Components matched by location are considered a replacement at the same
    location and get the status "replaced"; their nominal powers are still given
    in columns `p_existing` and `p_new`.

    Parameters
    ----------
    existing : :pandas:`pandas.DataFrame<DataFrame>` or \
        :geopandas:`geopandas.GeoDataFrame<GeoDataFrame>`
        Components currently in the grid. Index contains the component names.
        Must contain column `p_col` and, if given, `id_col` and `type_col`. For
        matching by location it must be a GeoDataFrame with a coordinate reference
        system.
    new : :pandas:`pandas.DataFrame<DataFrame>` or \
        :geopandas:`geopandas.GeoDataFrame<GeoDataFrame>`
        Components of the new scenario. Index contains the IDs of the new
        components. Same requirements as for `existing`.
    id_col : str or None
        Column with an ID that identifies the same component in both scenarios,
        e.g. a MaStR number or building ID. IDs must be unique within each
        dataframe (per type, if `type_col` is given); missing IDs are allowed and
        are not matched by ID. If None, no matching by ID is done. Default: None.
    type_col : str or None
        Column with the component type, e.g. the generator type. If given, only
        components of the same type are matched. Default: None.
    max_distance : float or None
        Maximum distance in m between two components to be matched by location.
        If None, no matching by location is done. Default: None.
    p_col : str
        Column with the nominal power. Default: "p_nom".
    atol : float
        Absolute tolerance in the unit of `p_col` below which the nominal power is
        considered unchanged. Default: 1e-6.

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        One row per matched pair and per unmatched component, with columns:

        * existing : name of the component in the grid, or NaN if it is new
        * new : ID of the component in the new scenario, or NaN if it is removed
        * matched_by : "id", "location", or None if not matched
        * distance : distance in m for components matched by location, else NaN
        * p_existing : nominal power in the grid, or NaN if the component is new
        * p_new : nominal power in the new scenario, or NaN if it is removed
        * status : "unchanged", "capacity_changed", "replaced", "removed" or
          "new"

    Raises
    ------
    ValueError
        If required columns are missing, IDs are not unique or matching by
        location is requested without geometries or coordinate reference system.

    """
    for name, df in (("existing", existing), ("new", new)):
        required = [p_col] + [c for c in (id_col, type_col) if c is not None]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Dataframe '{name}' is missing columns {missing}.")
        if df.index.has_duplicates:
            raise ValueError(f"Index of dataframe '{name}' contains duplicates.")

    pairs = []
    if id_col is not None:
        pairs.append(_match_by_id(existing, new, id_col, type_col))
    pairs = pd.concat(pairs, ignore_index=True) if pairs else _empty_pairs()

    if max_distance is not None:
        remaining_existing = existing.loc[~existing.index.isin(pairs.existing)]
        remaining_new = new.loc[~new.index.isin(pairs.new)]
        pairs = pd.concat(
            [
                pairs,
                _match_by_location(
                    remaining_existing, remaining_new, type_col, max_distance
                ),
            ],
            ignore_index=True,
        )

    pairs["p_existing"] = existing.loc[pairs.existing, p_col].to_numpy(dtype=float)
    pairs["p_new"] = new.loc[pairs.new, p_col].to_numpy(dtype=float)
    pairs["status"] = np.select(
        [
            pairs.matched_by == "location",
            np.isclose(pairs.p_existing, pairs.p_new, rtol=0.0, atol=atol),
        ],
        [STATUS_REPLACED, STATUS_UNCHANGED],
        default=STATUS_CAPACITY_CHANGED,
    )

    removed = existing.loc[~existing.index.isin(pairs.existing)]
    removed = pd.DataFrame(
        {
            "existing": removed.index,
            "new": np.nan,
            "matched_by": None,
            "distance": np.nan,
            "p_existing": removed[p_col].to_numpy(dtype=float),
            "p_new": np.nan,
            "status": STATUS_REMOVED,
        }
    )
    added = new.loc[~new.index.isin(pairs.new)]
    added = pd.DataFrame(
        {
            "existing": np.nan,
            "new": added.index,
            "matched_by": None,
            "distance": np.nan,
            "p_existing": np.nan,
            "p_new": added[p_col].to_numpy(dtype=float),
            "status": STATUS_NEW,
        }
    )

    frames = [df for df in (pairs, removed, added) if not df.empty]
    if frames:
        result = pd.concat(frames, ignore_index=True)
    else:
        result = _empty_pairs().assign(
            p_existing=pd.Series(dtype=float),
            p_new=pd.Series(dtype=float),
            status=pd.Series(dtype=object),
        )
    return result[
        [
            "existing",
            "new",
            "matched_by",
            "distance",
            "p_existing",
            "p_new",
            "status",
        ]
    ]


def _empty_pairs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "existing": pd.Series(dtype=object),
            "new": pd.Series(dtype=object),
            "matched_by": pd.Series(dtype=object),
            "distance": pd.Series(dtype=float),
        }
    )


def _match_by_id(
    existing: pd.DataFrame, new: pd.DataFrame, id_col: str, type_col: str | None
) -> pd.DataFrame:
    """Matches components with equal ID (and equal type, if given)."""
    keys = [id_col] + ([type_col] if type_col is not None else [])
    frames = {}
    for name, df in (("existing", existing), ("new", new)):
        df = df.loc[df[id_col].notna(), keys]
        duplicated = df[df.duplicated(keys, keep=False)]
        if not duplicated.empty:
            raise ValueError(
                f"IDs in column '{id_col}' of dataframe '{name}' are not unique: "
                f"{sorted(duplicated[id_col].unique().tolist())}."
            )
        frames[name] = df.rename_axis(None).reset_index(names=name)

    merged = frames["existing"].merge(frames["new"], on=keys, how="inner")
    if merged.empty:
        return _empty_pairs()
    return pd.DataFrame(
        {
            "existing": merged["existing"],
            "new": merged["new"],
            "matched_by": "id",
            "distance": np.nan,
        }
    )


def _match_by_location(
    existing: pd.DataFrame,
    new: pd.DataFrame,
    type_col: str | None,
    max_distance: float,
) -> pd.DataFrame:
    """Matches components one-to-one to the nearest one within `max_distance`."""
    if existing.empty or new.empty:
        return _empty_pairs()
    for name, df in (("existing", existing), ("new", new)):
        if not isinstance(df, gpd.GeoDataFrame) or df.crs is None:
            raise ValueError(
                f"Matching by location requires dataframe '{name}' to be a "
                f"GeoDataFrame with a coordinate reference system."
            )

    left = _to_distance_crs(existing, type_col, "existing")
    right = _to_distance_crs(new, type_col, "new")
    candidates = gpd.sjoin(
        left, right, how="inner", predicate="dwithin", distance=max_distance
    )
    if type_col is not None:
        candidates = candidates[candidates["type_left"] == candidates["type_right"]]
    if candidates.empty:
        return _empty_pairs()

    candidates = candidates.reset_index(drop=True)
    candidates["distance"] = (
        left.set_index("existing")
        .geometry.loc[candidates.existing]
        .distance(right.set_index("new").geometry.loc[candidates.new], align=False)
        .to_numpy()
    )
    # deterministic order: by distance, then by names
    candidates = candidates.sort_values(["distance", "existing", "new"], key=_sort_key)

    pairs = []
    used_existing, used_new = set(), set()
    for row in candidates.itertuples(index=False):
        if row.existing in used_existing or row.new in used_new:
            continue
        used_existing.add(row.existing)
        used_new.add(row.new)
        pairs.append((row.existing, row.new, row.distance))

    return pd.DataFrame(
        {
            "existing": [p[0] for p in pairs],
            "new": [p[1] for p in pairs],
            "matched_by": "location",
            "distance": [p[2] for p in pairs],
        }
    )


def _to_distance_crs(
    df: gpd.GeoDataFrame, type_col: str | None, name: str
) -> gpd.GeoDataFrame:
    """Keeps name, type and geometry and projects to the metric CRS."""
    columns = {"type": df[type_col].to_numpy()} if type_col is not None else {}
    return gpd.GeoDataFrame(
        {name: df.index.to_numpy(), **columns},
        geometry=df.geometry.to_numpy(),
        crs=df.crs,
    ).to_crs(DISTANCE_CRS)


def _sort_key(column: pd.Series) -> pd.Series:
    """Sorts names of mixed types consistently by their string representation."""
    return column if column.name == "distance" else column.astype(str)
