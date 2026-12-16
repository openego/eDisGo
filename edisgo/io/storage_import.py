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

from __future__ import annotations

import logging
import random

from typing import TYPE_CHECKING

import pandas as pd

from sqlalchemy.engine.base import Engine

from edisgo.io.db import session_scope_egon_data
from edisgo.tools.config import Config
from edisgo.tools.tools import (
    REGON_SCENARIOS,
    determine_bus_voltage_level,
    determine_grid_integration_voltage_level,
)

if TYPE_CHECKING:
    from edisgo import EDisGo

logger = logging.getLogger(__name__)


def home_batteries_oedb(
    edisgo_obj: EDisGo,
    scenario: str,
    engine: Engine,
):
    """
    Gets home battery data from oedb and integrates them into the grid.

    See :attr:`~.edisgo.EDisGo.import_home_batteries` for more information.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    scenario : str
        Scenario for which to retrieve home battery data. Possible options
        are "eGon2035" and "eGon100RE".
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.

    Returns
    --------
    list(str)
        List with names (as in index of
        :attr:`~.network.topology.Topology.storage_units_df`) of integrated storage
        units.

    """
    batteries_df = _query_home_batteries_oedb(
        engine=engine,
        scenario=scenario,
        building_ids=edisgo_obj.topology.loads_df.building_id.dropna().unique(),
        upper_power_limit=edisgo_obj.config["grid_connection"][
            "upper_limit_voltage_level_4"
        ],
    )

    if scenario in REGON_SCENARIOS:
        batteries_df, kept_batteries = _match_home_batteries(edisgo_obj, batteries_df)
        if batteries_df.empty:
            return kept_batteries
        return _home_batteries_grid_integration(edisgo_obj, batteries_df).append(
            kept_batteries
        )
    return _home_batteries_grid_integration(edisgo_obj, batteries_df)


def _match_home_batteries(edisgo_obj, batteries_df):
    """
    Matches home batteries in the grid with those of a scenario.

    Home batteries of the scenario are aggregated per building, as done by ding0.
    Home batteries already in the grid (e.g. from ding0) are matched with them via
    their building. Home batteries in grid and scenario keep their grid connection
    and get nominal power and capacity of the scenario. Home batteries in the grid
    that are not in the scenario are removed.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    batteries_df : :pandas:`pandas.DataFrame<DataFrame>`
        Home batteries of the scenario, see `batteries_df` in
        :func:`_home_batteries_grid_integration`.

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        Home batteries of the scenario, aggregated per building, that are not yet in
        the grid.
    :pandas:`pandas.Index<Index>`
        Names of the home batteries kept in the grid.

    """
    from edisgo.tools.component_matching import match_components

    batteries_df = batteries_df.groupby("building_id", as_index=False)[
        ["p_nom", "capacity"]
    ].sum()
    storage_units_df = edisgo_obj.topology.storage_units_df
    if "building_id" in storage_units_df.columns:
        existing = storage_units_df.loc[
            storage_units_df.building_id.notna(), ["building_id", "p_nom"]
        ].astype({"building_id": "int64"})
    else:
        existing = pd.DataFrame(columns=["building_id", "p_nom"])
    matching = match_components(
        existing, batteries_df, id_col="building_id", p_col="p_nom"
    )
    for status, df in matching.groupby("status"):
        logger.info(f"Home batteries {status}: {len(df)}")

    for name in matching.loc[matching.new.isna(), "existing"]:
        edisgo_obj.remove_component("storage_unit", name)
    kept = matching.dropna(subset=["existing", "new"])
    kept_new = batteries_df.loc[kept.new]
    edisgo_obj.topology._storage_units_df.loc[kept.existing, "p_nom"] = (
        kept_new.p_nom.values
    )
    edisgo_obj.topology._storage_units_df.loc[kept.existing, "max_hours"] = (
        kept_new.capacity / kept_new.p_nom
    ).values
    return batteries_df[~batteries_df.index.isin(kept.new)].copy(), pd.Index(
        kept.existing
    )


def _query_home_batteries_oedb(
    engine: Engine,
    scenario: str,
    building_ids,
    upper_power_limit: float,
    limit: int | None = None,
):
    """Query home batteries for selected buildings from the OEP."""

    config = Config()
    (egon_home_batteries,) = config.import_tables_from_oep(
        engine, ["egon_home_batteries"], "supply"
    )

    with session_scope_egon_data(engine) as session:
        query = (
            session.query(
                egon_home_batteries.building_id,
                egon_home_batteries.p_nom,
                egon_home_batteries.capacity,
            )
            .filter(
                egon_home_batteries.scenario == scenario,
                egon_home_batteries.building_id.in_(building_ids),
                egon_home_batteries.p_nom <= upper_power_limit,
            )
            .order_by(egon_home_batteries.index)
        )
        if limit is not None:
            query = query.limit(limit)

        return pd.read_sql(sql=query.statement, con=engine, index_col=None)


def _home_batteries_grid_integration(edisgo_obj, batteries_df):
    """
    Integrates home batteries into the grid.

    See :attr:`~.edisgo.EDisGo.import_home_batteries` for more information on grid
    integration.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    batteries_df : :pandas:`pandas.DataFrame<DataFrame>`
        Dataframe containing data on home storage units to integrate into the grid.
        Columns are:

            * p_nom : float
                Nominal electric power of storage in MW.
            * building_id : int
                Building ID of the building the storage is in.
            * capacity : float
                Storage capacity in MWh.

    Returns
    --------
    list(str)
        List with names (as in index of
        :attr:`~.network.topology.Topology.storage_units_df`) of integrated storage
        units.

    """

    def _integrate(bat_df):
        # filter batteries that are too large to be integrated into LV level
        batteries_large = bat_df[
            bat_df.p_nom
            > edisgo_obj.config["grid_connection"]["upper_limit_voltage_level_7"]
        ]
        batteries_small = bat_df[
            bat_df.p_nom
            <= edisgo_obj.config["grid_connection"]["upper_limit_voltage_level_7"]
        ]

        # integrate small batteries at buildings
        edisgo_obj.topology.storage_units_df = pd.concat(
            [edisgo_obj.topology.storage_units_df, batteries_small]
        )
        # accumulate integrated battery names in a plain list (built into an Index
        # once at the end) to avoid O(n^2) per-iteration Index.append below
        int_bats_list: list = list(batteries_small.index)

        # integrate larger batteries - if generator/load is already connected to
        # higher voltage level it can be integrated at same bus, otherwise it is
        # integrated based on geolocation
        int_bats_own_grid_conn_list: list = []
        # collect same-bus rows and concat them into storage_units_df once after the
        # loop to avoid O(n^2) per-iteration pd.concat (rows are independent additions,
        # so batching keeps the same resulting frame and row order)
        same_bus_rows: list = []
        for bat in batteries_large.index:
            # check if building is already connected to a voltage level equal to or
            # higher than the voltage level the battery should be connected to
            bus = batteries_large.at[bat, "bus"]
            voltage_level_bus = determine_bus_voltage_level(edisgo_obj, bus)
            voltage_level_bat = determine_grid_integration_voltage_level(
                edisgo_obj, batteries_large.at[bat, "p_nom"]
            )

            if voltage_level_bat >= voltage_level_bus:
                # integrate at same bus as generator/load
                same_bus_rows.append(batteries_large.loc[[bat], :])
                int_bats_list.append(bat)
            else:
                # integrate based on geolocation
                bat_name = edisgo_obj.integrate_component_based_on_geolocation(
                    comp_type="storage_unit",
                    voltage_level=voltage_level_bat,
                    geolocation=(
                        edisgo_obj.topology.buses_df.at[bus, "x"],
                        edisgo_obj.topology.buses_df.at[bus, "y"],
                    ),
                    add_ts=False,
                    p_nom=batteries_large.at[bat, "p_nom"],
                    max_hours=batteries_large.at[bat, "max_hours"],
                    building_id=batteries_large.at[bat, "building_id"],
                    type="home_storage",
                )
                int_bats_list.append(bat_name)
                int_bats_own_grid_conn_list.append(bat)

        # concat all collected same-bus rows in one operation (O(n) instead of O(n^2))
        if same_bus_rows:
            edisgo_obj.topology.storage_units_df = pd.concat(
                [edisgo_obj.topology.storage_units_df, *same_bus_rows]
            )
        int_bats = pd.Index(int_bats_list)
        int_bats_own_grid_conn = pd.Index(int_bats_own_grid_conn_list)
        return int_bats, int_bats_own_grid_conn

    # add further information needed in storage_units_df
    batteries_df["max_hours"] = batteries_df["capacity"] / batteries_df["p_nom"]
    batteries_df.drop("capacity", axis=1, inplace=True)
    batteries_df["type"] = "home_storage"
    batteries_df["control"] = "PQ"
    # add storage name as index
    batteries_df["index"] = batteries_df.apply(
        lambda _: f"Storage_{_.building_id}", axis=1
    )
    batteries_df.set_index("index", drop=True, inplace=True)

    # check for duplicated storage names and choose random name for duplicates
    tmp = batteries_df.index.append(edisgo_obj.topology.storage_units_df.index)
    duplicated_indices = tmp[tmp.duplicated()]
    for duplicate in duplicated_indices:
        # find unique name
        random.seed(a=duplicate)
        new_name = duplicate
        while new_name in tmp:
            new_name = f"{duplicate}_{random.randint(10**1, 10**2)}"
        # change name in batteries_df
        batteries_df.rename(index={duplicate: new_name}, inplace=True)

    # integrate into grid
    # first try integrating at same bus as PV rooftop plant
    if "building_id" in edisgo_obj.topology.generators_df.columns:
        # join bus information for those storage units that are in the same building
        # as a generator
        generators_df = edisgo_obj.topology.generators_df
        building_id_busses = (
            generators_df.drop_duplicates(subset=["building_id"])
            .set_index("building_id")
            .loc[:, ["bus"]]
        )
        batteries_df = batteries_df.join(
            building_id_busses, how="left", on="building_id"
        )

        # differentiate between batteries that can be integrated using generator bus ID
        # and those using load bus ID
        batteries_gens_df = batteries_df.dropna(subset=["bus"])
        batteries_loads_df = batteries_df[batteries_df.bus.isna()]
        batteries_loads_df.drop("bus", axis=1, inplace=True)

        # integrate batteries that can be integrated at generator bus
        integrated_batteries, integrated_batteries_own_grid_conn = _integrate(
            batteries_gens_df
        )

    else:
        batteries_loads_df = batteries_df
        integrated_batteries = pd.Index([])
        integrated_batteries_own_grid_conn = pd.Index([])

    # integrate remaining home batteries at same bus as building
    if not batteries_loads_df.empty:
        # join busses corresponding to building ID
        loads_df = edisgo_obj.topology.loads_df
        building_id_busses = (
            loads_df[loads_df.type == "conventional_load"]
            .drop_duplicates(subset=["building_id"])
            .set_index("building_id")
            .loc[:, ["bus"]]
        )
        batteries_loads_df = batteries_loads_df.join(
            building_id_busses, how="left", on="building_id"
        )

        # integrate batteries that can be integrated at load bus
        integrated_batteries_2, integrated_batteries_own_grid_conn_2 = _integrate(
            batteries_loads_df
        )
        integrated_batteries = integrated_batteries.append(integrated_batteries_2)
        integrated_batteries_own_grid_conn = integrated_batteries_own_grid_conn.append(
            integrated_batteries_own_grid_conn_2
        )

    # check if all storage units were integrated
    if not len(batteries_df) == len(integrated_batteries):
        raise ValueError("Not all home batteries could be integrated into the grid.")

    # logging messages
    logger.debug(f"{sum(batteries_df.p_nom):.2f} MW of home batteries integrated.")
    if not batteries_loads_df.empty:
        logger.debug(
            f"Of this {sum(batteries_loads_df.p_nom):.2f} MW do not have a generator "
            f"with the same building ID."
        )
    if len(integrated_batteries_own_grid_conn) > 0:
        logger.debug(
            f"{sum(batteries_df.loc[integrated_batteries_own_grid_conn, 'p_nom']):.2f} "
            f"MW of home battery capacity was integrated at a new bus."
        )

    return integrated_batteries
