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

import logging
import os

import pandas as pd

if "READTHEDOCS" not in os.environ:
    from shapely.ops import transform

from edisgo.tools.geo import proj2equidistant

logger = logging.getLogger(__name__)


def grid_expansion_costs(edisgo_obj, without_generator_import=False):
    """
    Calculates topology expansion costs for each reinforced transformer and line
    in kEUR.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    without_generator_import : bool
        If True excludes lines that were added in the generator import to
        connect new generators to the topology from calculation of topology expansion
        costs. Default: False.

    Returns
    -------
    `pandas.DataFrame<DataFrame>`
        DataFrame containing type and costs plus in the case of lines the
        line length and number of parallel lines of each reinforced
        transformer and line. Index of the DataFrame is the name of either line
        or transformer. Columns are the following:

        type : str
            Transformer size or cable name

        total_costs : float
            Costs of equipment in kEUR. For lines the line length and number of
            parallel lines is already included in the total costs.

        quantity : int
            For transformers quantity is always one, for lines it specifies the
            number of parallel lines.

        length : float
            Length of line or in case of parallel lines all lines in km.

        voltage_level : str {'lv' | 'mv' | 'mv/lv'}
            Specifies voltage level the equipment is in.

    Notes
    -------
    Total network expansion costs can be obtained through
    self.grid_expansion_costs.total_costs.sum().

    """

    def _get_transformer_costs(trafos):
        hvmv_trafos = trafos[
            trafos.index.isin(edisgo_obj.topology.transformers_hvmv_df.index)
        ].index
        mvlv_trafos = trafos[
            trafos.index.isin(edisgo_obj.topology.transformers_df.index)
        ].index
        costs_trafos = pd.DataFrame(
            {
                "costs_transformers": len(hvmv_trafos)
                * [float(edisgo_obj.config["costs_transformers"]["mv"])],
                "voltage_level": len(hvmv_trafos) * ["hv/mv"],
            },
            index=hvmv_trafos,
        )
        costs_trafos = pd.concat(
            [
                costs_trafos,
                pd.DataFrame(
                    {
                        "costs_transformers": len(mvlv_trafos)
                        * [float(edisgo_obj.config["costs_transformers"]["lv"])],
                        "voltage_level": len(mvlv_trafos) * ["mv/lv"],
                    },
                    index=mvlv_trafos,
                ),
            ]
        )
        return costs_trafos.loc[trafos.index, :]

    def _get_line_costs(lines_added):
        costs_lines = line_expansion_costs(edisgo_obj, lines_added.index)
        # Align quantity to costs_lines index and compute elementwise (vectorised
        # equivalent of the former per-row apply).
        quantity_aligned = lines_added["quantity"].reindex(costs_lines.index)
        costs_lines["costs"] = (
            costs_lines["costs_earthworks"]
            + costs_lines["costs_cable"] * quantity_aligned
        )

        return costs_lines[["costs", "voltage_level"]]

    costs = pd.DataFrame(dtype=float)

    if without_generator_import:
        equipment_changes = edisgo_obj.results.equipment_changes.loc[
            edisgo_obj.results.equipment_changes.iteration_step > 0
        ]
    else:
        equipment_changes = edisgo_obj.results.equipment_changes

    # costs for transformers
    if not equipment_changes.empty:
        transformers = equipment_changes[
            equipment_changes.equipment.str.contains("Transformer")
            | equipment_changes.equipment.str.contains("transformer")
        ]
        added_transformers = transformers[transformers["change"] == "added"]
        removed_transformers = transformers[transformers["change"] == "removed"]
        # check if any of the added transformers were later removed
        added_removed_transformers = added_transformers.loc[
            added_transformers["equipment"].isin(removed_transformers["equipment"])
        ]
        added_transformers = added_transformers[
            ~added_transformers["equipment"].isin(added_removed_transformers.equipment)
        ]
        # calculate costs for transformers
        all_trafos = pd.concat(
            [
                edisgo_obj.topology.transformers_hvmv_df,
                edisgo_obj.topology.transformers_df,
            ]
        )
        trafos = all_trafos.loc[added_transformers["equipment"]]
        # calculate costs for each transformer
        transformer_costs = _get_transformer_costs(trafos)
        costs = pd.concat(
            [
                costs,
                pd.DataFrame(
                    {
                        "type": trafos.type_info.values,
                        "total_costs": transformer_costs.costs_transformers,
                        "quantity": len(trafos) * [1],
                        "voltage_level": transformer_costs.voltage_level,
                    },
                    index=trafos.index,
                ),
            ]
        )

        # costs for lines
        # get changed lines
        lines = equipment_changes.loc[
            equipment_changes.index.isin(edisgo_obj.topology.lines_df.index)
        ]
        lines_added = lines.iloc[
            (
                lines.equipment
                == edisgo_obj.topology.lines_df.loc[lines.index, "type_info"]
            ).values
        ]["quantity"].to_frame()
        lines_added_unique = lines_added.index.unique()
        lines_added = (
            lines_added.groupby(level=0).sum().loc[lines_added_unique, ["quantity"]]
        )
        # use the minimum of quantity and num_parallel, as sometimes lines are added
        # and in a next reinforcement step removed again, e.g. when feeder is split
        # at 2/3 and a new single standard line is added
        lines_added = pd.merge(
            lines_added,
            edisgo_obj.topology.lines_df.loc[:, ["num_parallel"]],
            how="left",
            left_index=True,
            right_index=True,
        )
        lines_added["quantity_added"] = lines_added.loc[
            :, ["quantity", "num_parallel"]
        ].min(axis=1)
        lines_added["length"] = edisgo_obj.topology.lines_df.loc[
            lines_added.index, "length"
        ]
        if not lines_added.empty:
            line_costs = _get_line_costs(lines_added)
            costs = pd.concat(
                [
                    costs,
                    pd.DataFrame(
                        {
                            "type": edisgo_obj.topology.lines_df.loc[
                                lines_added.index, "type_info"
                            ].values,
                            "total_costs": line_costs.costs.values,
                            "length": (
                                lines_added.quantity_added * lines_added.length
                            ).values,
                            "quantity": lines_added.quantity_added.values,
                            "voltage_level": line_costs.voltage_level.values,
                        },
                        index=lines_added.index,
                    ),
                ]
            )

    # if no costs incurred write zero costs to DataFrame
    if costs.empty:
        costs = pd.concat(
            [
                costs,
                pd.DataFrame(
                    {
                        "type": ["N/A"],
                        "total_costs": [0],
                        "length": [0],
                        "quantity": [0],
                        "voltage_level": "",
                        "mv_feeder": "",
                    },
                    index=["No reinforced equipment."],
                ),
            ]
        )

    return costs


def line_expansion_costs(edisgo_obj, lines_names=None):
    """
    Returns costs for earthwork and per added cable in kEUR as well as voltage level
    for chosen lines.

    Parameters
    -----------
    edisgo_obj : :class:`~.EDisGo`
        eDisGo object
    lines_names: None or list(str)
        List of names of lines to return cost information for. If None, it is returned
        for all lines in :attr:`~.network.topology.Topology.lines_df`.

    Returns
    -------
    costs: :pandas:`pandas.DataFrame<DataFrame>`
        Dataframe with names of lines in index and columns 'costs_earthworks' with
        earthwork costs in kEUR, 'costs_cable' with costs per cable/line in kEUR, and
        'voltage_level' with information on voltage level the line is in.

    """
    if lines_names is None:
        lines_df = edisgo_obj.topology.lines_df.loc[:, ["length"]]
    else:
        lines_df = edisgo_obj.topology.lines_df.loc[lines_names, ["length"]]
    mv_lines = lines_df[
        lines_df.index.isin(edisgo_obj.topology.mv_grid.lines_df.index)
    ].index
    lv_lines = lines_df[~lines_df.index.isin(mv_lines)].index

    # get population density in people/km^2
    # transform area to calculate area in km^2
    projection = proj2equidistant(int(edisgo_obj.config["geo"]["srid"]))
    sqm2sqkm = 1e6
    population_density = edisgo_obj.topology.grid_district["population"] / (
        transform(projection, edisgo_obj.topology.grid_district["geom"]).area / sqm2sqkm
    )
    if population_density <= 500:
        population_density = "rural"
    else:
        population_density = "urban"

    costs_cable_mv = float(edisgo_obj.config["costs_cables"]["mv_cable"])
    costs_cable_lv = float(edisgo_obj.config["costs_cables"]["lv_cable"])
    costs_cable_earthwork_mv = float(
        edisgo_obj.config["costs_cables"][
            f"mv_cable_incl_earthwork_{population_density}"
        ]
    )
    costs_cable_earthwork_lv = float(
        edisgo_obj.config["costs_cables"][
            f"lv_cable_incl_earthwork_{population_density}"
        ]
    )

    costs_lines = pd.DataFrame(
        {
            "costs_earthworks": (costs_cable_earthwork_mv - costs_cable_mv)
            * lines_df.loc[mv_lines].length,
            "costs_cable": costs_cable_mv * lines_df.loc[mv_lines].length,
            "voltage_level": ["mv"] * len(mv_lines),
        },
        index=mv_lines,
    )

    costs_lines = pd.concat(
        [
            costs_lines,
            pd.DataFrame(
                {
                    "costs_earthworks": (costs_cable_earthwork_lv - costs_cable_lv)
                    * lines_df.loc[lv_lines].length,
                    "costs_cable": costs_cable_lv * lines_df.loc[lv_lines].length,
                    "voltage_level": ["lv"] * len(lv_lines),
                },
                index=lv_lines,
            ),
        ]
    )
    return costs_lines.loc[lines_df.index]


def transformer_expansion_costs(edisgo_obj, transformer_names=None):
    """
    Returns costs per transformer in kEUR as well as voltage level they are in.

    Parameters
    -----------
    edisgo_obj : :class:`~.EDisGo`
        eDisGo object
    transformer_names: None or list(str)
        List of names of transformers to return cost information for. If None, it is
        returned for all transformers in
        :attr:`~.network.topology.Topology.transformers_df` and
        :attr:`~.network.topology.Topology.transformers_hvmv_df`.

    Returns
    -------
    costs: :pandas:`pandas.DataFrame<DataFrame>`
        Dataframe with names of transformers in index and columns 'costs' with
        costs per transformer in kEUR and 'voltage_level' with information on voltage
        level the transformer is in.

    """
    transformers_df = pd.concat(
        [
            edisgo_obj.topology.transformers_df.copy(),
            edisgo_obj.topology.transformers_hvmv_df.copy(),
        ]
    )
    if transformer_names is not None:
        transformers_df = transformers_df.loc[transformer_names, ["type_info"]]

    if len(transformers_df) == 0:
        return pd.DataFrame(columns=["costs", "voltage_level"])

    hvmv_transformers = transformers_df[
        transformers_df.index.isin(edisgo_obj.topology.transformers_hvmv_df.index)
    ].index
    mvlv_transformers = transformers_df[
        transformers_df.index.isin(edisgo_obj.topology.transformers_df.index)
    ].index

    costs_hvmv = float(edisgo_obj.config["costs_transformers"]["mv"])
    costs_mvlv = float(edisgo_obj.config["costs_transformers"]["lv"])

    costs_df = pd.DataFrame(
        {
            "costs": costs_hvmv,
            "voltage_level": "hv/mv",
        },
        index=hvmv_transformers,
    )
    costs_df = pd.concat(
        [
            costs_df,
            pd.DataFrame(
                {
                    "costs": costs_mvlv,
                    "voltage_level": "mv/lv",
                },
                index=mvlv_transformers,
            ),
        ]
    )
    return costs_df


def grid_connection_costs(edisgo_obj, buses_before):
    """
    Returns costs in kEUR of the lines built to connect new components.

    New components (generators, loads and storage units) that are not connected to an
    existing bus get a bus of their own and are connected to the grid by a new line,
    e.g. in :attr:`~.EDisGo.integrate_component_based_on_geolocation`. This function
    returns the costs of these lines. Lines created by splitting an existing line to
    connect a component in between are not part of it, as no new cable is laid.
    Components connected to an existing bus (e.g. at the bus of their building) do
    not cause connection costs.

    Typical usage::

        buses_before = edisgo.topology.buses_df.index
        edisgo.import_heat_pumps(...)
        costs = grid_connection_costs(edisgo, buses_before)

    Parameters
    -----------
    edisgo_obj : :class:`~.EDisGo`
    buses_before : list(str) or :pandas:`pandas.Index<Index>`
        Names of the buses in :attr:`~.network.topology.Topology.buses_df` before
        the new components were connected.

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        Dataframe with names of the connection lines in index and columns 'costs'
        with costs of the line including earthwork in kEUR, 'length' in km,
        'voltage_level' ('mv' or 'lv') and 'components' with the names of the
        components the line connects (comma separated). Costs per km are taken from
        the 'costs_cables' section of the grid expansion config, see
        :func:`line_expansion_costs`.

    """
    topology = edisgo_obj.topology
    components = pd.concat(
        [
            topology.generators_df.bus,
            topology.loads_df.bus,
            topology.storage_units_df.bus,
        ]
    )
    new_buses = topology.buses_df.index.difference(pd.Index(buses_before))
    new_component_buses = new_buses.intersection(components.unique())
    lines_df = topology.lines_df[
        topology.lines_df.bus0.isin(new_component_buses)
        | topology.lines_df.bus1.isin(new_component_buses)
    ]

    costs = line_expansion_costs(edisgo_obj, lines_df.index)
    costs["costs"] = costs.costs_earthworks + costs.costs_cable * lines_df.num_parallel
    costs["length"] = lines_df.length
    component_bus = lines_df.bus1.where(
        lines_df.bus1.isin(new_component_buses), lines_df.bus0
    )
    names_per_bus = components.groupby(components).apply(
        lambda comps: ", ".join(comps.index)
    )
    costs["components"] = component_bus.map(names_per_bus)
    return costs.loc[:, ["costs", "length", "voltage_level", "components"]]
