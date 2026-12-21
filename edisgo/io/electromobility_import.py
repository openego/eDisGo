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

import json
import logging
import os

from collections import Counter
from pathlib import Path, PurePath
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from numpy.random import default_rng
from sklearn import preprocessing
from sqlalchemy.engine.base import Engine

from edisgo.io.db import get_srid_of_db_table, session_scope_egon_data
from edisgo.tools.config import Config
from edisgo.tools.tools import REGON_SCENARIOS

if "READTHEDOCS" not in os.environ:
    import geopandas as gpd

if TYPE_CHECKING:
    from edisgo import EDisGo

logger = logging.getLogger(__name__)

min_max_scaler = preprocessing.MinMaxScaler()

COLUMNS = {
    "integrated_charging_parks_df": ["edisgo_id"],
    "charging_processes_df": [
        "ags",
        "car_id",
        "destination",
        "use_case",
        "nominal_charging_capacity_kW",
        "grid_charging_capacity_kW",
        "chargingdemand_kWh",
        "park_time_timesteps",
        "park_start_timesteps",
        "park_end_timesteps",
    ],
    "simbev_config_df": [
        "eta_cp",
        "stepsize",
        "start_date",
        "end_date",
        "soc_min",
        "grid_timeseries",
        "grid_timeseries_by_usecase",
        "days",
    ],
    "matching_demand_and_location": ["charging_park_id", "charging_point_id"],
    "potential_charging_parks_gdf": [
        "ags",
        "use_case",
        "user_centric_weight",
        "geometry",
    ],
    "available_charging_points_df": [
        "park_end_timesteps",
        "nominal_charging_capacity_kW",
        "charging_park_id",
        "use_case",
    ],
}

DTYPES = {
    "charging_processes_df": {
        "ags": np.uint32,
        "car_id": np.uint32,
        "destination": str,
        "use_case": str,
        "nominal_charging_capacity_kW": np.float64,
        "grid_charging_capacity_kW": np.float64,
        "chargingdemand_kWh": np.float64,
        "park_time_timesteps": np.uint16,
        "park_start_timesteps": np.uint16,
        "park_end_timesteps": np.uint16,
    },
    "simbev_config_df": {
        "eta_cp": float,
        "stepsize": int,
        "soc_min": float,
        "grid_timeseries": bool,
        "grid_timeseries_by_usecase": bool,
    },
    "potential_charging_parks_gdf": {
        "ags": np.uint32,
        "use_case": str,
        "user_centric_weight": np.float64,
    },
}

KEEP_COLS = {"potential_charging_parks_gdf": ["user_centric_weight", "geometry"]}

USECASES = ["hpc", "public", "home", "work"]

PRIVATE_DESTINATIONS = {
    "0_work": "work",
    "6_home": "home",
}


def import_electromobility_from_dir(
    edisgo_obj: EDisGo,
    simbev_directory: PurePath | str,
    tracbev_directory: PurePath | str,
    **kwargs,
):
    """
    Import electromobility data from
    `SimBEV <https://github.com/rl-institut/simbev>`_ and
    `TracBEV <https://github.com/rl-institut/tracbev>`_ from directory.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    simbev_directory : str or pathlib.PurePath
        SimBEV directory holding SimBEV data.
    tracbev_directory : str or pathlib.PurePath
        TracBEV directory holding TracBEV data.
    kwargs :
        Kwargs may contain any further attributes you want to specify.

        gc_to_car_rate_home : float
            Specifies the minimum rate between potential charging parks
            points for the use case "home" and the total number of cars.
            Default 0.5 .
        gc_to_car_rate_work : float
            Specifies the minimum rate between potential charging parks
            points for the use case "work" and the total number of cars.
            Default 0.25 .
        gc_to_car_rate_public : float
            Specifies the minimum rate between potential charging parks
            points for the use case "public" and the total number of cars.
            Default 0.1 .
        gc_to_car_rate_hpc : float
            Specifies the minimum rate between potential charging parks
            points for the use case "hpc" and the total number of cars.
            Default 0.005 .
        mode_parking_times : str
            If the mode_parking_times is set to "frugal" only parking times
            with any charging demand are imported. Default "frugal".
        charging_processes_dir : str
            Charging processes sub-directory. Default None.
        simbev_config_file : str
            Name of the simbev config file. Default "metadata_simbev_run.json".

    """
    # TODO: SimBEV is in development and this import will need constant
    #  updating for now
    edisgo_obj.electromobility.charging_processes_df = read_csvs_charging_processes(
        simbev_directory,
        mode=kwargs.pop("mode_parking_times", "frugal"),
        csv_dir=kwargs.pop("charging_processes_dir", None),
    )

    edisgo_obj.electromobility.simbev_config_df = read_simbev_config_df(
        simbev_directory,
        edisgo_obj,
        simbev_config_file=kwargs.pop("simbev_config_file", "metadata_simbev_run.json"),
    )

    potential_charging_parks_gdf = read_gpkg_potential_charging_parks(
        tracbev_directory,
        edisgo_obj,
    )
    edisgo_obj.electromobility.potential_charging_parks_gdf = (
        assure_minimum_potential_charging_parks(
            edisgo_obj=edisgo_obj,
            potential_charging_parks_gdf=potential_charging_parks_gdf,
            **kwargs,
        )
    )


def sort_charging_processes(charging_processes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sorts charging processes by content and re-indexes them from zero.

    The sort key spans all columns of
    :attr:`~.network.electromobility.Electromobility.charging_processes_df`, so that
    the order does not depend on the row order of the input (neither the database nor
    os.listdir guarantee any order). Using all columns also orders rows sharing car,
    park start and park end, e.g. the driving rows imported with
    ``mode_parking_times`` "not_frugal". Rows that still tie are identical in all
    columns, so their order does not matter.

    Parameters
    ----------
    charging_processes_df : :pandas:`pandas.DataFrame<DataFrame>`
        Charging processes as described in
        :attr:`~.network.electromobility.Electromobility.charging_processes_df`.

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        Sorted charging processes with an index starting at zero.

    """
    first = ["car_id", "park_start_timesteps", "park_end_timesteps"]
    by = first + [c for c in COLUMNS["charging_processes_df"] if c not in first]

    return charging_processes_df.sort_values(by=by).reset_index(drop=True)


def read_csvs_charging_processes(csv_path, mode="frugal", csv_dir=None):
    """
    Reads all CSVs in a given path and returns a DataFrame with all
    `SimBEV <https://github.com/rl-institut/simbev>`_ charging processes.

    Parameters
    ----------
    csv_path : str
        Main path holding SimBEV output data
    mode : str
        Returns all information if None. Returns only rows with charging
        demand greater than 0 if "frugal". Default: "frugal".
    csv_dir : str
        Optional sub-directory holding charging processes CSVs under path.
        Default: None.

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        DataFrame with AGS, car ID, trip destination, charging use case
        (private or public), netto charging capacity, charging demand,
        charge start, charge end, potential charging park ID and charging point
        ID.

    """
    if csv_dir is not None:
        csv_path = os.path.join(csv_path, csv_dir)

    files = []

    for dirpath, dirnames, filenames in os.walk(csv_path):
        files.extend(
            Path(os.path.join(dirpath, f)) for f in filenames if f.endswith(".csv")
        )

    if not files:
        raise ValueError(f"Couldn't find any CSVs in path {csv_path}.")

    files.sort()

    # wrapper function for csv files read in with map_except function
    def rd_csv(file):
        ags = int(file[1].parts[-2])
        car_id = file[0]
        try:
            return pd.read_csv(file[1]).assign(ags=ags, car_id=car_id)
        except Exception:
            logger.warning(f"File '{file[1]}' couldn't be read and is skipped.")

            return pd.DataFrame()

    df = pd.concat(map(rd_csv, list(enumerate(files))), ignore_index=True)

    if mode == "frugal":
        df = df.loc[df.chargingdemand_kWh > 0]

    df = df.rename(columns={"location": "destination"})

    df = sort_charging_processes(
        df[COLUMNS["charging_processes_df"]].astype(DTYPES["charging_processes_df"])
    )

    return pd.merge(
        df,
        pd.DataFrame(columns=COLUMNS["matching_demand_and_location"]),
        how="outer",
        left_index=True,
        right_index=True,
    )


def read_simbev_config_df(
    path, edisgo_obj, simbev_config_file="metadata_simbev_run.json"
):
    """
    Get `SimBEV <https://github.com/rl-institut/simbev>`_ config data.

    Parameters
    ----------
    path : str
        Main path holding SimBEV output data.
    edisgo_obj : :class:`~.EDisGo`
    simbev_config_file : str
        SimBEV config file name. Default: "metadata_simbev_run.json".

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        DataFrame with used random seed, used threads, stepsize in minutes,
        year, scenarette, simulated days, maximum number of cars per AGS,
        completed standing times and time series per AGS and used ramp up
        data CSV.

    """
    try:
        if simbev_config_file is not None:
            with open(os.path.join(path, simbev_config_file)) as f:
                data = json.load(f)

            df = pd.DataFrame.from_dict(
                data["config"]["basic"], orient="index"
            ).T.astype(DTYPES["simbev_config_df"])

            for col in ["start_date", "end_date"]:
                df[col] = pd.to_datetime(df[col])

            return df.assign(days=(df.end_date - df.start_date).iat[0].days + 1)

    except Exception:
        logger.warning(
            "SimBEV config file could not be imported. Charging point "
            "efficiency is set to 100%, the stepsize is set to 15 minutes "
            "and the simulated days are estimated from the charging "
            "processes."
        )

        mx_t = edisgo_obj.electromobility.charging_processes_df.park_end_timesteps.max()
        data = {
            "eta_cp": [1.0],
            "stepsize": [15],
            "days": [np.ceil(mx_t / (4 * 24))],
        }
        return pd.DataFrame(data=data, index=[0])


def read_gpkg_potential_charging_parks(path, edisgo_obj):
    """
    Get GeoDataFrame with all
    `TracBEV <https://github.com/rl-institut/tracbev>`_ potential charging parks.

    Parameters
    ----------
    path : str
        Main path holding TracBEV data.
    edisgo_obj : :class:`~.EDisGo`

    Returns
    -------
    :geopandas:`GeoDataFrame`
        GeoDataFrame with AGS, charging use case (home, work, public or
        hpc), user-centric weight and geometry.

    """
    files = [f for f in os.listdir(path) if f.endswith(".gpkg")]

    potential_charging_parks_gdf_list = []

    if isinstance(path, str):
        path = Path(path)

    for f in files:
        gdf = gpd.read_file(path / f)

        if "undefined" in gdf.crs.name.lower():
            gdf = gdf.set_crs(epsg=3035, allow_override=True).to_crs(
                epsg=edisgo_obj.topology.grid_district["srid"]
            )
        else:
            gdf = gdf.to_crs(epsg=edisgo_obj.topology.grid_district["srid"])

        gdf = gdf.rename(
            columns={
                "charge_spots": "user_centric_weight",
                "potential": "user_centric_weight",
            }
        )

        # drop unnecessary columns
        gdf = gdf[KEEP_COLS["potential_charging_parks_gdf"]]

        # add ags and use case info as well as normalize weights 0..1
        gdf = gdf.assign(
            user_centric_weight=min_max_scaler.fit_transform(
                gdf.user_centric_weight.values.reshape(-1, 1)
            ),
            ags=int(f.split(".")[0].split("_")[-1]),
            use_case=f.split(".")[0].split("_")[-2],
        )

        potential_charging_parks_gdf_list.append(gdf)

    potential_charging_parks_gdf = gpd.GeoDataFrame(
        pd.concat(
            potential_charging_parks_gdf_list,
            ignore_index=True,
        ),
        crs=potential_charging_parks_gdf_list[0].crs,
    )

    return potential_charging_parks_gdf


def assure_minimum_potential_charging_parks(
    edisgo_obj: EDisGo,
    potential_charging_parks_gdf: gpd.GeoDataFrame,
    **kwargs,
):
    """
    Ensures a minimum number of potential charging parks per use case.

    For each use case the number of potential charging parks (grid connection points)
    must be at least ``gc_to_car_rate`` times the number of cars. If too few are
    available, existing potential charging parks of the use case (or, if there are
    none, randomly drawn public ones) are duplicated until the ratio is met.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    potential_charging_parks_gdf : :geopandas:`GeoDataFrame`
        Potential charging parks to check and, if necessary, extend.

    Other Parameters
    ----------------
    gc_to_car_rate_home : float
        Minimum ratio of home charging parks to cars. Default: 0.5.
    gc_to_car_rate_work : float
        Minimum ratio of work charging parks to cars. Default: 0.25.
    gc_to_car_rate_public : float
        Minimum ratio of public charging parks to cars. Default: 0.1.
    gc_to_car_rate_hpc : float
        Minimum ratio of high-power charging parks to cars. Default: 0.005.

    Returns
    -------
    :geopandas:`GeoDataFrame`
        Potential charging parks with the minimum number per use case assured, sorted
        and reprojected to the grid's coordinate reference system.

    """
    # sort by content so that the result does not depend on the row order of the
    # input (the database and os.listdir do not guarantee any order)
    potential_charging_parks_gdf = (
        potential_charging_parks_gdf.assign(
            wkt=potential_charging_parks_gdf.geometry.to_wkt()
        )
        .sort_values(
            by=["use_case", "ags", "user_centric_weight", "wkt"],
            ascending=[True, True, False, True],
        )
        .drop(columns="wkt")
    )

    # ensure minimum number of potential charging parks per car
    num_cars = len(edisgo_obj.electromobility.charging_processes_df.car_id.unique())

    for use_case in USECASES:
        if use_case == "home":
            gc_to_car_rate = kwargs.get("gc_to_car_rate_home", 0.5)
        elif use_case == "work":
            gc_to_car_rate = kwargs.get("gc_to_car_rate_work", 0.25)
        elif use_case == "public":
            gc_to_car_rate = kwargs.get("gc_to_car_rate_public", 0.1)
        elif use_case == "hpc":
            gc_to_car_rate = kwargs.get("gc_to_car_rate_hpc", 0.005)

        use_case_gdf = potential_charging_parks_gdf.loc[
            potential_charging_parks_gdf.use_case == use_case
        ]

        num_gcs = len(use_case_gdf)

        # if tracbev doesn't provide possible grid connections choose a
        # random public potential charging park and duplicate
        if num_gcs == 0:
            logger.warning(
                f"There are no potential charging parks for use case {use_case}. "
                f"Therefore 10 % of public potential charging parks are duplicated "
                f"randomly and assigned to use case {use_case}."
            )

            public_gcs = potential_charging_parks_gdf.loc[
                potential_charging_parks_gdf.use_case == "public"
            ]

            random_gcs = public_gcs.sample(
                int(np.ceil(len(public_gcs) / 10)),
                random_state=edisgo_obj.topology.mv_grid.id,
            ).assign(use_case=use_case)

            potential_charging_parks_gdf = pd.concat(
                [
                    potential_charging_parks_gdf,
                    random_gcs,
                ],
                ignore_index=True,
            )
            use_case_gdf = potential_charging_parks_gdf.loc[
                potential_charging_parks_gdf.use_case == use_case
            ]
            num_gcs = len(use_case_gdf)

        # escape zero division
        actual_gc_to_car_rate = np.Infinity if num_cars == 0 else num_gcs / num_cars

        # duplicate potential charging parks until desired quantity is ensured
        max_it = 50
        n = 0

        while actual_gc_to_car_rate < gc_to_car_rate and n < max_it:
            logger.info(
                f"Duplicating potential charging parks to meet the desired grid "
                f"connections to cars rate of {gc_to_car_rate * 100:.2f} % for "
                f"use case {use_case}. Iteration: {n + 1}."
            )

            if actual_gc_to_car_rate * 2 < gc_to_car_rate:
                potential_charging_parks_gdf = pd.concat(
                    [
                        potential_charging_parks_gdf,
                        use_case_gdf,
                    ],
                    ignore_index=True,
                )

            else:
                extra_gcs = (
                    int(np.ceil(num_gcs * gc_to_car_rate / actual_gc_to_car_rate))
                    - num_gcs
                )

                extra_gdf = use_case_gdf.sample(
                    n=extra_gcs, random_state=edisgo_obj.topology.mv_grid.id
                )

                potential_charging_parks_gdf = pd.concat(
                    [
                        potential_charging_parks_gdf,
                        extra_gdf,
                    ],
                    ignore_index=True,
                )

            use_case_gdf = potential_charging_parks_gdf.loc[
                potential_charging_parks_gdf.use_case == use_case
            ]

            num_gcs = len(use_case_gdf)

            actual_gc_to_car_rate = num_gcs / num_cars

            n += 1

    # sort GeoDataFrame
    potential_charging_parks_gdf = potential_charging_parks_gdf.sort_values(
        by=["use_case", "ags", "user_centric_weight"], ascending=[True, True, False]
    ).reset_index(drop=True)

    # in case of polygons use the centroid as potential charging parks point
    # and set crs to match edisgo object
    return (
        potential_charging_parks_gdf.assign(
            geometry=potential_charging_parks_gdf.geometry.representative_point()
        )
        .to_crs(epsg=edisgo_obj.topology.grid_district["srid"])
        .astype(DTYPES["potential_charging_parks_gdf"])
    )


def distribute_charging_demand(edisgo_obj, **kwargs):
    """
    Distribute charging demand from SimBEV onto potential charging parks from TracBEV.

    The charging processes are not re-sorted here. The readers return them sorted by
    :func:`sort_charging_processes`, so that the result does not depend on the row
    order of the input; a frame set by hand should be sorted the same way.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    kwargs :
        Kwargs may contain any further attributes you want to specify.

        mode : str
            Distribution mode. If the mode is set to "user_friendly" only the
            simbev weights are used for the distribution. If the mode is
            "grid_friendly" also grid conditions are respected.
            Default "user_friendly".
        generators_weight_factor : float
            Weighting factor of the generators weight within an LV grid in
            comparison to the loads weight. Default 0.5.
        distance_weight : float
            Weighting factor for the distance between a potential charging park
            and its nearest substation in comparison to the combination of
            the generators and load factors of the LV grids.
            Default 1 / 3.
        user_friendly_weight : float
            Weighting factor of the user friendly weight in comparison to the
            grid friendly weight. Default 0.5.

    """
    distribute_private_charging_demand(edisgo_obj)

    distribute_public_charging_demand(edisgo_obj, **kwargs)


def get_weights_df(edisgo_obj, potential_charging_park_indices, **kwargs):
    """
    Get weights per potential charging point for a given set of grid connection indices.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    potential_charging_park_indices : list
        List of potential charging parks indices

    Other Parameters
    -----------------
    mode : str
        Only use user friendly weights ("user_friendly") or combine with
        grid friendly weights ("grid_friendly"). Default: "user_friendly".
    user_friendly_weight : float
        Weight of user friendly weight if mode "grid_friendly". Default: 0.5.
    distance_weight: float
        Grid friendly weight is a combination of the installed capacity of
        generators and loads within a LV grid and the distance towards the
        nearest substation. This parameter sets the weight for the distance
        parameter. Default: 1/3.

    Returns
    -------
    :pandas:`pandas.DataFrame<DataFrame>`
        DataFrame with numeric weights

    """

    def _get_lv_grid_weights():
        """
        DataFrame containing technical data of LV grids.

        Returns
        --------
        :pandas:`pandas.DataFrame<DataFrame>`
            Columns of the DataFrame are:
                peak_generation_capacity : float
                    Cumulative peak generation capacity of generators in the network in
                    MW.

                p_set : float
                    Cumulative peak load of loads in the network in MW.

                substation_capacity : float
                    Cumulative capacity of transformers to overlaying network.

                generators_weight : float
                    Weighting used in grid friendly siting of public charging points.
                    In the case of generators the weight is defined by dividing the
                    peak_generation_capacity by substation_capacity and norming the
                    results from 0 .. 1. A higher weight is more attractive.

                loads_weight : float
                    Weighting used in grid friendly siting of public charging points.
                    In the case of loads the weight is defined by dividing the
                    p_set by substation_capacity and norming the results from 0 .. 1.
                    The result is then substracted from 1 as the higher the p_set is
                    in relation to the substation_capacity the less attractive this LV
                    grid is for new loads from a grid perspective. A higher weight is
                    more attractive.

        """
        lv_grids = list(edisgo_obj.topology.mv_grid.lv_grids)

        lv_grids_df = pd.DataFrame(
            index=[_._id for _ in lv_grids],
            columns=[
                "peak_generation_capacity",
                "substation_capacity",
                "generators_weight",
                "p_set",
                "loads_weight",
            ],
        )

        lv_grids_df.peak_generation_capacity = [
            _.peak_generation_capacity for _ in lv_grids
        ]

        lv_grids_df.substation_capacity = [
            _.transformers_df.s_nom.sum() for _ in lv_grids
        ]

        min_max_scaler = preprocessing.MinMaxScaler()
        lv_grids_df.generators_weight = lv_grids_df.peak_generation_capacity.divide(
            lv_grids_df.substation_capacity
        )
        lv_grids_df.generators_weight = min_max_scaler.fit_transform(
            lv_grids_df.generators_weight.values.reshape(-1, 1)
        )

        lv_grids_df.p_set = [_.p_set for _ in lv_grids]

        lv_grids_df.loads_weight = lv_grids_df.p_set.divide(
            lv_grids_df.substation_capacity
        )
        lv_grids_df.loads_weight = 1 - min_max_scaler.fit_transform(
            lv_grids_df.loads_weight.values.reshape(-1, 1)
        )
        return lv_grids_df

    mode = kwargs.get("mode", "user_friendly")

    if mode == "user_friendly":
        weights = [
            _.user_centric_weight
            for _ in edisgo_obj.electromobility.potential_charging_parks
            if _.id in potential_charging_park_indices
        ]
    elif mode == "grid_friendly":
        potential_charging_parks = list(
            edisgo_obj.electromobility.potential_charging_parks
        )

        user_friendly_weights = [
            _.user_centric_weight
            for _ in potential_charging_parks
            if _.id in potential_charging_park_indices
        ]

        lv_grids_df = _get_lv_grid_weights()

        generators_weight_factor = kwargs.get("generators_weight_factor", 0.5)
        loads_weight_factor = 1 - generators_weight_factor

        combined_weights = (
            generators_weight_factor * lv_grids_df["generators_weight"]
            + loads_weight_factor * lv_grids_df["loads_weight"]
        )

        lv_grid_ids = [
            _.nearest_substation["lv_grid_id"] for _ in potential_charging_parks
        ]

        load_and_generator_capacity_weights = [
            combined_weights.at[lv_grid_id] for lv_grid_id in lv_grid_ids
        ]

        # fmt: off
        distance_weights = (
            edisgo_obj.electromobility._potential_charging_parks_df.distance_weight
            .tolist()
        )
        # fmt: on

        distance_weight = kwargs.get("distance_weight", 1 / 3)

        grid_friendly_weights = [
            (1 - distance_weight) * load_and_generator_capacity_weights[i]
            + distance_weight * distance_weights[i]
            for i in range(len(distance_weights))
        ]

        user_friendly_weight = kwargs.get("user_friendly_weight", 0.5)

        weights = [
            (1 - user_friendly_weight) * grid_friendly_weights[i]
            + user_friendly_weight * user_friendly_weights[i]
            for i in range(len(grid_friendly_weights))
        ]

    else:
        raise ValueError(
            "Provided mode is not valid, needs to be 'user_friendly' or "
            "'grid_friendly'."
        )
    return pd.DataFrame(weights)


def normalize(weights_df):
    """
    Normalize a given DataFrame so that its sum equals 1 and return a
    flattened Array.

    Parameters
    ----------
    weights_df : :pandas:`pandas.DataFrame<DataFrame>`
        DataFrame with single numeric column

    Returns
    -------
    Numpy 1-D array
        Array with normalized weights

    """
    if weights_df.sum().sum() == 0:
        return np.array([1 / len(weights_df) for _ in range(len(weights_df))])
    else:
        return weights_df.divide(weights_df.sum().sum()).T.to_numpy().flatten()


def combine_weights(
    potential_charging_park_indices, designated_charging_point_capacity_df, weights_df
):
    """
    Add designated charging capacity weights into the initial weights and
    normalize weights

    Parameters
    ----------
    potential_charging_park_indices : list
        List of potential charging parks indices
    designated_charging_point_capacity_df :
        :pandas:`pandas.DataFrame<DataFrame>`
        DataFrame with designated charging point capacity per potential
        charging park
    weights_df : :pandas:`pandas.DataFrame<DataFrame>`
        DataFrame with initial user or combined weights

    Returns
    -------
    Numpy 1-D array
        Array with normalized weights

    """
    capacity_df = designated_charging_point_capacity_df.loc[
        potential_charging_park_indices
    ]

    capacity_weights = (
        1
        - min_max_scaler.fit_transform(
            capacity_df.designated_charging_point_capacity.values.reshape(-1, 1)
        )
    ).flatten()

    user_df = weights_df.loc[potential_charging_park_indices]

    user_df[0] += capacity_weights

    return normalize(user_df)


def weighted_random_choice(
    edisgo_obj,
    potential_charging_park_indices,
    car_id,
    destination,
    charging_point_id,
    normalized_weights,
    rng=None,
):
    """
    Weighted random choice of a potential charging park. Setting the chosen
    values into :obj:`~.network.electromobility.Electromobility.charging_processes_df`

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    potential_charging_park_indices : list
        List of potential charging parks indices
    car_id : int
        Car ID
    destination : str
        Trip destination
    charging_point_id : int
        Charging Point ID
    normalized_weights : Numpy 1-D array
        Array with normalized weights
    rng : Numpy random generator
        If None a random generator with seed=charging_point_id is
        initialized

    Returns
    -------
    :obj:`int`
        Chosen Charging Park ID

    """
    if rng is None:
        rng = default_rng(seed=charging_point_id)

    charging_park_id = rng.choice(
        a=potential_charging_park_indices,
        p=normalized_weights,
    )

    edisgo_obj.electromobility.charging_processes_df.loc[
        (edisgo_obj.electromobility.charging_processes_df.car_id == car_id)
        & (edisgo_obj.electromobility.charging_processes_df.destination == destination)
    ] = edisgo_obj.electromobility.charging_processes_df.loc[
        (edisgo_obj.electromobility.charging_processes_df.car_id == car_id)
        & (edisgo_obj.electromobility.charging_processes_df.destination == destination)
    ].assign(
        charging_park_id=charging_park_id,
        charging_point_id=charging_point_id,
    )

    return charging_park_id


def distribute_private_charging_demand(edisgo_obj: EDisGo) -> None:
    """
    Distributes all private charging processes. Each car gets its own
    private charging point if a charging process takes place.

    Private charging covers the ``work`` and ``home`` use cases. The cars are
    processed grouped by destination, and for ``home`` additionally by
    administrative zone (``ags``). For every car a potential charging park is
    drawn with a weighted random choice; the weights combine static user-centric
    weights with a capacity-based term that discourages parks to which charging
    demand has already been assigned, so the draws depend on the running
    assignment and are inherently sequential.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`

    Notes
    -----
    The drawn charging park and charging point are recorded per
    ``(car_id, destination)`` and written back to
    :attr:`~.network.electromobility.Electromobility.charging_processes_df` in a
    single vectorised step after the loop, rather than once per car. A per-car
    write-back matches ``car_id`` and ``destination`` against the whole frame for
    every car, which is ``O(cars x rows)`` and dominates the runtime on large
    grids; collecting the assignment and applying it once is ``O(rows)``. The
    nominal charging capacity per car is likewise looked up once via ``groupby``
    instead of filtering the destination frame for every car. The weighted random
    draws are unaffected, so the resulting assignment is identical.

    """
    try:
        rng = default_rng(seed=edisgo_obj.topology.id)
    except Exception:
        rng = None

    private_charging_df = edisgo_obj.electromobility.charging_processes_df.loc[
        (edisgo_obj.electromobility.charging_processes_df.chargingdemand_kWh > 0)
        & edisgo_obj.electromobility.charging_processes_df.use_case.isin(
            ["home", "work"]
        )
    ]

    charging_point_id = 0

    user_centric_weights_df = get_weights_df(
        edisgo_obj, edisgo_obj.electromobility.potential_charging_parks_gdf.index
    )

    designated_charging_point_capacity_df = pd.DataFrame(
        index=user_centric_weights_df.index,
        columns=["designated_charging_point_capacity"],
        data=0.0,
        dtype=float,
    )

    eta = edisgo_obj.electromobility.eta_charging_points
    parks_gdf = edisgo_obj.electromobility.potential_charging_parks_gdf

    # The chosen charging park and charging point are recorded per
    # (car_id, destination) and written back to charging_processes_df in a single
    # vectorised step after the loop. The previous code wrote inside the loop (via
    # weighted_random_choice), scanning the whole frame for every car -- O(cars x
    # rows), the dominant cost on large grids. The stochastic draws are unchanged,
    # so the resulting assignment is identical.
    assigned_park_id = {}
    assigned_point_id = {}

    for destination in private_charging_df.destination.sort_values().unique():
        private_charging_destination_df = private_charging_df.loc[
            private_charging_df.destination == destination
        ]

        use_case = PRIVATE_DESTINATIONS[destination]

        # nominal charging capacity per car (first occurrence), precomputed once
        # instead of filtering the destination frame for every car
        capacity_per_car = private_charging_destination_df.groupby("car_id")[
            "nominal_charging_capacity_kW"
        ].first()

        if use_case == "work":
            potential_charging_park_indices = parks_gdf.loc[
                parks_gdf.use_case == use_case
            ].index

            for car_id in private_charging_destination_df.car_id.sort_values().unique():
                weights = combine_weights(
                    potential_charging_park_indices,
                    designated_charging_point_capacity_df,
                    user_centric_weights_df,
                )

                draw_rng = default_rng(seed=charging_point_id) if rng is None else rng
                charging_park_id = draw_rng.choice(
                    a=potential_charging_park_indices, p=weights
                )
                assigned_park_id[(car_id, destination)] = charging_park_id
                assigned_point_id[(car_id, destination)] = charging_point_id

                charging_capacity = capacity_per_car.at[car_id] / eta

                designated_charging_point_capacity_df.at[
                    charging_park_id, "designated_charging_point_capacity"
                ] += charging_capacity

                charging_point_id += 1

        elif use_case == "home":
            for ags in private_charging_destination_df.ags.sort_values().unique():
                private_charging_ags_df = private_charging_destination_df.loc[
                    private_charging_destination_df.ags == ags
                ]

                potential_charging_park_indices = parks_gdf.loc[
                    (parks_gdf.ags == ags) & (parks_gdf.use_case == use_case)
                ].index

                for car_id in private_charging_ags_df.car_id.sort_values().unique():
                    weights = combine_weights(
                        potential_charging_park_indices,
                        designated_charging_point_capacity_df,
                        user_centric_weights_df,
                    )

                    draw_rng = (
                        default_rng(seed=charging_point_id) if rng is None else rng
                    )
                    drawn_charging_park_id = draw_rng.choice(
                        a=potential_charging_park_indices, p=weights
                    )
                    assigned_park_id[(car_id, destination)] = drawn_charging_park_id
                    assigned_point_id[(car_id, destination)] = charging_point_id

                    charging_capacity = capacity_per_car.at[car_id]

                    designated_charging_point_capacity_df.at[
                        drawn_charging_park_id, "designated_charging_point_capacity"
                    ] += charging_capacity

                    charging_point_id += 1

        else:
            raise ValueError(f"Destination {destination} is unknown.")

    # write the recorded charging park and point assignment back to
    # charging_processes_df in one vectorised step
    charging_processes_df = edisgo_obj.electromobility.charging_processes_df
    if assigned_park_id:
        key_index = pd.MultiIndex.from_arrays(
            [charging_processes_df["car_id"], charging_processes_df["destination"]]
        )
        mapped_park_id = pd.Series(assigned_park_id).reindex(key_index)
        mapped_point_id = pd.Series(assigned_point_id).reindex(key_index)
        update = mapped_park_id.notna().to_numpy()
        charging_processes_df.loc[update, "charging_park_id"] = (
            mapped_park_id.to_numpy()[update]
        )
        charging_processes_df.loc[update, "charging_point_id"] = (
            mapped_point_id.to_numpy()[update]
        )


def distribute_public_charging_demand(edisgo_obj, **kwargs):
    """
    Distributes all public charging processes. For each process it is
    checked if a matching charging point exists to minimize the
    number of charging points.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`

    """
    public_charging_df = edisgo_obj.electromobility.charging_processes_df.loc[
        (edisgo_obj.electromobility.charging_processes_df.chargingdemand_kWh > 0)
        & edisgo_obj.electromobility.charging_processes_df.use_case.isin(
            ["public", "hpc"]
        )
    ].sort_values(
        by=["park_start_timesteps", "park_end_timesteps"],
        ascending=[True, True],
    )

    try:
        rng = default_rng(seed=edisgo_obj.topology.id)
    except Exception:
        rng = default_rng(seed=1)

    available_charging_points_df = pd.DataFrame(
        columns=COLUMNS["available_charging_points_df"]
    )

    grid_and_user_centric_weights_df = get_weights_df(
        edisgo_obj,
        edisgo_obj.electromobility.potential_charging_parks_gdf.index,
        **kwargs,
    )

    designated_charging_point_capacity_df = pd.DataFrame(
        index=grid_and_user_centric_weights_df.index,
        columns=["designated_charging_point_capacity"],
        data=0.0,
        dtype=float,
    )

    columns = [
        "destination",
        "use_case",
        "park_start_timesteps",
        "park_end_timesteps",
        "nominal_charging_capacity_kW",
    ]

    for (
        idx,
        destination,
        use_case,
        park_start_timesteps,
        park_end_timesteps,
        nominal_charging_capacity_kW,
    ) in public_charging_df[columns].itertuples():
        matching_charging_points_df = available_charging_points_df.loc[
            (available_charging_points_df.park_end_timesteps < park_start_timesteps)
            & (
                available_charging_points_df.nominal_charging_capacity_kW.round(1)
                == round(nominal_charging_capacity_kW, 1)
            )
        ]

        if len(matching_charging_points_df) > 0:
            potential_charging_park_indices = matching_charging_points_df.index

            weights = normalize(
                grid_and_user_centric_weights_df.loc[
                    matching_charging_points_df.charging_park_id
                ]
            )

            charging_point_s = matching_charging_points_df.loc[
                rng.choice(a=potential_charging_park_indices, p=weights)
            ]

            edisgo_obj.electromobility.charging_processes_df.at[
                idx, "charging_park_id"
            ] = charging_point_s["charging_park_id"]

            edisgo_obj.electromobility.charging_processes_df.at[
                idx, "charging_point_id"
            ] = charging_point_s.name

            available_charging_points_df.at[
                charging_point_s.name, "park_end_timesteps"
            ] = park_end_timesteps

        else:
            potential_charging_park_indices = (
                edisgo_obj.electromobility.potential_charging_parks_gdf.loc[
                    (
                        edisgo_obj.electromobility.potential_charging_parks_gdf.use_case
                        == use_case
                    )
                ].index
            )

            weights = combine_weights(
                potential_charging_park_indices,
                designated_charging_point_capacity_df,
                grid_and_user_centric_weights_df,
            )

            charging_park_id = rng.choice(
                a=potential_charging_park_indices,
                p=weights,
            )

            # fmt: off
            charging_point_id = (
                edisgo_obj.electromobility.charging_processes_df.charging_point_id
                .max()
                + 1
            )
            # fmt: on

            if charging_point_id != charging_point_id:
                charging_point_id = 0

            edisgo_obj.electromobility.charging_processes_df.at[
                idx, "charging_park_id"
            ] = charging_park_id

            edisgo_obj.electromobility.charging_processes_df.at[
                idx, "charging_point_id"
            ] = charging_point_id

            available_charging_points_df.loc[charging_point_id] = (
                edisgo_obj.electromobility.charging_processes_df.loc[
                    idx, available_charging_points_df.columns
                ].tolist()
            )

            designated_charging_point_capacity_df.at[
                charging_park_id, "designated_charging_point_capacity"
            ] += nominal_charging_capacity_kW


def determine_grid_connection_capacity(
    total_charging_point_capacity, lower_limit=0.3, upper_limit=1.0, minimum_factor=0.45
):
    """
    Scales the total charging-point capacity to a grid connection capacity.

    Applies a simultaneity (diversity) factor: capacities up to ``lower_limit`` are
    connected in full, capacities of ``upper_limit`` and above are scaled by
    ``minimum_factor``, and in between the connection capacity is interpolated
    linearly from ``lower_limit`` to ``minimum_factor * upper_limit``. The returned
    capacity therefore never decreases with a larger total charging-point capacity.

    Parameters
    ----------
    total_charging_point_capacity : float
        Summed nominal capacity of the charging points in MW.
    lower_limit : float
        Capacity in MW below which no reduction is applied. Default: 0.3.
    upper_limit : float
        Capacity in MW at and above which the full ``minimum_factor`` reduction
        applies. Default: 1.0.
    minimum_factor : float
        Simultaneity factor applied at and above ``upper_limit``. Default: 0.45.

    Returns
    -------
    float
        Required grid connection capacity in MW.

    Raises
    ------
    ValueError
        If ``minimum_factor * upper_limit`` is smaller than ``lower_limit``. The
        connection capacity would then drop between ``lower_limit`` and
        ``upper_limit``, so a larger park would get a smaller connection.

    """
    if minimum_factor * upper_limit < lower_limit:
        raise ValueError(
            "The grid connection capacity is not monotonic for these parameters: "
            f"minimum_factor * upper_limit ({minimum_factor * upper_limit}) is "
            f"smaller than lower_limit ({lower_limit})."
        )

    if total_charging_point_capacity <= lower_limit:
        return total_charging_point_capacity
    elif total_charging_point_capacity >= upper_limit:
        return minimum_factor * total_charging_point_capacity
    else:
        return lower_limit + (minimum_factor * upper_limit - lower_limit) / (
            upper_limit - lower_limit
        ) * (total_charging_point_capacity - lower_limit)


def integrate_charging_parks(edisgo_obj, **kwargs):
    """
    Integrates all designated charging parks into the grid.

    The charging time series at each charging park are not set in this function.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`

    Other Parameters
    ----------------
    kwargs :
        Options of the grid connection, e.g. `connect_to_load_bus`, that are passed
        on to
        :attr:`~.edisgo.EDisGo.integrate_component_based_on_geolocation`.

    """
    charging_parks = list(edisgo_obj.electromobility.potential_charging_parks)

    # Only integrate charging parks with designated charging points
    designated_charging_parks = [
        cp
        for cp in charging_parks
        if (cp.designated_charging_point_capacity > 0) and cp.within_grid
    ]

    charging_park_ids = [_.id for _ in designated_charging_parks]

    comp_type = "charging_point"

    # integrate ChargingPoints and save the names of the eDisGo ID
    edisgo_ids = [
        edisgo_obj.integrate_component_based_on_geolocation(
            comp_type=comp_type,
            geolocation=cp.geometry,
            sector=cp.use_case,
            add_ts=False,
            p_set=cp.grid_connection_capacity,
            **kwargs,
        )
        for cp in designated_charging_parks
    ]

    edisgo_obj.electromobility.integrated_charging_parks_df = pd.DataFrame(
        columns=COLUMNS["integrated_charging_parks_df"],
        data=edisgo_ids,
        index=charging_park_ids,
    )


def import_electromobility_from_oedb(
    edisgo_obj: EDisGo,
    scenario: str,
    engine: Engine,
    **kwargs,
):
    """
    Gets electromobility data for specified scenario from oedb.

    Electromobility data includes data on standing times, charging demand,
    etc. per vehicle, as well as information on potential charging point locations.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    scenario : str
        Scenario for which to retrieve electromobility data. Possible options
        are 'eGon2035' and 'eGon100RE'.
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.

    Other Parameters
    ----------------
    kwargs :
        Possible options are `gc_to_car_rate_home`, `gc_to_car_rate_work`,
        `gc_to_car_rate_public`, `gc_to_car_rate_hpc`, and `mode_parking_times`. See
        parameter documentation of `import_electromobility_data_kwds` parameter in
        :attr:`~.EDisGo.import_electromobility` for more information.

    """
    edisgo_obj.electromobility.charging_processes_df = charging_processes_from_oedb(
        edisgo_obj=edisgo_obj, engine=engine, scenario=scenario, **kwargs
    )
    edisgo_obj.electromobility.simbev_config_df = simbev_config_from_oedb(
        scenario=scenario, engine=engine
    )
    potential_charging_parks_gdf = potential_charging_parks_from_oedb(
        edisgo_obj=edisgo_obj, engine=engine, **kwargs
    )
    edisgo_obj.electromobility.potential_charging_parks_gdf = (
        assure_minimum_potential_charging_parks(
            edisgo_obj=edisgo_obj,
            potential_charging_parks_gdf=potential_charging_parks_gdf,
            **kwargs,
        )
    )


def simbev_config_from_oedb(
    scenario: str,
    engine: Engine,
):
    """
    Gets :attr:`~.network.electromobility.Electromobility.simbev_config_df`
    for specified scenario from oedb.

    Parameters
    ----------
    scenario : str
        Scenario for which to retrieve electromobility data. Possible options
        are 'eGon2035' and 'eGon100RE'.
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.

    Returns
    --------
    :pandas:`pandas.DataFrame<DataFrame>`
        See :attr:`~.network.electromobility.Electromobility.simbev_config_df` for
        more information.

    """
    df = _query_simbev_config_from_oedb(scenario=scenario, engine=engine)

    return df.assign(days=(df.end_date - df.start_date).iat[0].days + 1)


def _query_simbev_config_from_oedb(scenario: str, engine: Engine):
    """Query SimBEV metadata from the OEP."""

    config = Config()
    (egon_ev_metadata,) = config.import_tables_from_oep(
        engine, ["egon_ev_metadata"], "demand"
    )

    with session_scope_egon_data(engine) as session:
        query = session.query(egon_ev_metadata).filter(
            egon_ev_metadata.scenario == scenario
        )

        return pd.read_sql(sql=query.statement, con=query.session.bind)


def potential_charging_parks_from_oedb(
    edisgo_obj: EDisGo,
    engine: Engine,
):
    """
    Gets :attr:`~.network.electromobility.Electromobility.potential_charging_parks_gdf`
    data from oedb.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.

    Returns
    --------
    :geopandas:`geopandas.GeoDataFrame<GeoDataFrame>`
        See
        :attr:`~.network.electromobility.Electromobility.potential_charging_parks_gdf`
        for more information.

    """
    crs = edisgo_obj.topology.grid_district["srid"]
    gdf = _query_potential_charging_parks_from_oedb(
        edisgo_obj=edisgo_obj,
        engine=engine,
    )

    return gdf.to_crs(crs).assign(ags=0)


def _query_potential_charging_parks_from_oedb(
    edisgo_obj: EDisGo,
    engine: Engine,
    limit: int | None = None,
):
    """Query potential charging parks from the OEP."""

    config = Config()
    (egon_emob_charging_infrastructure,) = config.import_tables_from_oep(
        engine, ["egon_emob_charging_infrastructure"], "grid"
    )

    with session_scope_egon_data(engine) as session:
        srid = get_srid_of_db_table(session, egon_emob_charging_infrastructure.geometry)

        query = session.query(
            egon_emob_charging_infrastructure.cp_id,
            egon_emob_charging_infrastructure.use_case,
            egon_emob_charging_infrastructure.weight.label("user_centric_weight"),
            egon_emob_charging_infrastructure.geometry.label("geom"),
        ).filter(egon_emob_charging_infrastructure.mv_grid_id == edisgo_obj.topology.id)
        if limit is not None:
            query = query.limit(limit)

        return gpd.read_postgis(
            sql=query.statement,
            con=query.session.bind,
            geom_col="geom",
            crs=f"EPSG:{srid}",
            index_col="cp_id",
        )


def charging_processes_from_oedb(
    edisgo_obj: EDisGo, engine: Engine, scenario: str, **kwargs
):
    """
    Gets :attr:`~.network.electromobility.Electromobility.charging_processes_df` data
    for specified scenario from oedb.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.
    scenario : str
        Scenario for which to retrieve data. Possible options are 'eGon2035' and
        'eGon100RE'.

    Other Parameters
    ----------------
    kwargs :
        Possible option is `mode_parking_times`. See parameter documentation of
        `import_electromobility_data_kwds` parameter in
        :attr:`~.EDisGo.import_electromobility` for more information.

    Returns
    --------
    :pandas:`pandas.DataFrame<DataFrame>`
        See :attr:`~.network.electromobility.Electromobility.charging_processes_df` for
        more information.

    """
    pool, ev_trips_df = _query_charging_processes_from_oedb(
        edisgo_obj=edisgo_obj,
        engine=engine,
        scenario=scenario,
        mode_parking_times=kwargs.get("mode_parking_times", "frugal"),
    )

    # duplicate EVs that were chosen more than once from EV pool
    df_list = []
    last_id = 0
    n_max = max(pool.values())
    for i in range(n_max, 0, -1):
        evs = sorted([ev_id for ev_id, count in pool.items() if count >= i])
        df = ev_trips_df.loc[ev_trips_df.car_id.isin(evs)]
        mapping = {ev: count + last_id for count, ev in enumerate(evs)}
        df.car_id = df.car_id.map(mapping)
        last_id = max(mapping.values()) + 1
        df_list.append(df)
    df = pd.concat(df_list, ignore_index=True)

    # make sure count starts at 0
    if df.park_start_timesteps.min() == 1:
        df.loc[:, ["park_start_timesteps", "park_end_timesteps"]] -= 1

    return sort_charging_processes(
        df.assign(
            ags=0,
            park_time_timesteps=df.park_end_timesteps - df.park_start_timesteps + 1,
            charging_park_id=np.nan,
            charging_point_id=np.nan,
        ).astype(DTYPES["charging_processes_df"])
    )


def _query_charging_processes_from_oedb(
    edisgo_obj: EDisGo,
    engine: Engine,
    scenario: str,
    mode_parking_times: str | None = "frugal",
    pool_limit: int | None = None,
    trip_limit: int | None = None,
):
    """Query the EV pool and its charging processes from the OEP."""

    config = Config()
    egon_ev_mv_grid_district, egon_ev_trip = config.import_tables_from_oep(
        engine, ["egon_ev_mv_grid_district", "egon_ev_trip"], "demand"
    )

    scenario_variation = {"eGon2035": "NEP C 2035", "eGon100RE": "Reference 2050"}
    with session_scope_egon_data(engine) as session:
        query = session.query(egon_ev_mv_grid_district.egon_ev_pool_ev_id).filter(
            egon_ev_mv_grid_district.scenario == scenario,
            egon_ev_mv_grid_district.scenario_variation == scenario_variation[scenario],
            egon_ev_mv_grid_district.bus_id == edisgo_obj.topology.id,
        )
        if pool_limit is not None:
            query = query.limit(pool_limit)

        pool = Counter(pd.read_sql(sql=query.statement, con=engine).egon_ev_pool_ev_id)

    with session_scope_egon_data(engine) as session:
        query = session.query(
            egon_ev_trip.egon_ev_pool_ev_id.label("car_id"),
            egon_ev_trip.use_case,
            egon_ev_trip.location.label("destination"),
            egon_ev_trip.charging_capacity_nominal.label(
                "nominal_charging_capacity_kW"
            ),
            egon_ev_trip.charging_capacity_grid.label("grid_charging_capacity_kW"),
            egon_ev_trip.charging_demand.label("chargingdemand_kWh"),
            egon_ev_trip.park_start.label("park_start_timesteps"),
            egon_ev_trip.park_end.label("park_end_timesteps"),
        ).filter(
            egon_ev_trip.scenario == scenario,
            egon_ev_trip.egon_ev_pool_ev_id.in_(pool.keys()),
        )
        if mode_parking_times == "frugal":
            query = query.filter(egon_ev_trip.charging_demand > 0)
        if trip_limit is not None:
            query = query.limit(trip_limit)

        ev_trips_df = pd.read_sql(sql=query.statement, con=engine)

    return pool, ev_trips_df


#: eDisGo sector of charging points by use case of the reGon charging locations.
#: Same mapping as used by ding0 to integrate charging points from reGon-data.
REGON_CHARGING_POINT_SECTORS = {
    "home_detached": "home",
    "home_apartment": "home",
    "work": "work",
    "depot": "work",
    "street": "public",
    "retail": "public",
    "urban_fast": "hpc",
    "highway_fast": "hpc",
}

#: Use cases of home charging locations, which are aggregated per building.
REGON_HOME_USE_CASES = ("home_detached", "home_apartment")


def import_electromobility_from_regon(
    edisgo_obj: EDisGo,
    scenario: str,
    engine: Engine,
    **kwargs,
):
    """
    Imports and integrates electromobility data of a reGon scenario.

    In contrast to the eGon scenarios, charging locations in reGon-data are already
    assigned to an MV grid and a voltage level, so that charging demand does not
    need to be distributed to potential charging parks. Each charging location is
    a charging park, except for home charging locations in voltage level 7, which
    are aggregated per building as done by ding0: each is assigned to the nearest
    building of the grid within `max_distance_home`.

    Charging points already in the grid (e.g. from ding0) are matched with the
    charging parks of the scenario using
    :func:`~.tools.component_matching.match_components`: other charging points by
    their `source_id` ("charging_location_<location_id>"), home charging points by
    their building. Matched charging points keep their grid connection and get the
    nominal power of the scenario, charging points not in the scenario are removed
    and new charging parks are integrated.

    The charging time series are not set in this function, see
    :attr:`~.EDisGo.apply_charging_strategy`.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    scenario : str
        Scenario for which to import electromobility data. Possible options are
        'status2024', 'reGon2037' and 'reGon2045'.
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.

    Other Parameters
    ----------------
    mode_parking_times : str
        If "frugal", only charging processes with a charging demand are imported.
        Default: "frugal".
    max_distance_home : float
        Maximum distance in m between a home charging location and the building it
        is assigned to. Default: 50 (as in ding0).

    """
    from edisgo.tools.component_matching import STATUS_NEW, match_components

    if scenario not in REGON_SCENARIOS:
        raise ValueError(
            f"Scenario '{scenario}' is not a reGon scenario. Possible options are "
            f"{list(REGON_SCENARIOS)}."
        )

    locations_gdf = _query_regon_charging_locations(
        edisgo_obj=edisgo_obj, scenario=scenario, engine=engine
    )
    parks_gdf, location_to_park = _regon_charging_parks(
        edisgo_obj, locations_gdf, kwargs.get("max_distance_home", 50)
    )

    # match charging points in grid with charging parks of the scenario; charging
    # points with a source ID not stemming from a reGon charging location (e.g. bus
    # depots added by ding0) are not part of this data and are therefore kept
    cps_df = edisgo_obj.topology.charging_points_df
    if "source_id" in cps_df.columns:
        cps_df = cps_df[
            cps_df.source_id.isna()
            | cps_df.source_id.astype(str).str.startswith("charging_location_")
        ]
    existing = pd.DataFrame(
        {"match_id": _regon_match_id(cps_df), "p_set": cps_df.p_set},
        index=cps_df.index,
    )
    new = pd.DataFrame(
        {"match_id": parks_gdf.match_id, "p_set": parks_gdf.p_set},
        index=parks_gdf.index,
    )
    matching = match_components(existing, new, id_col="match_id", p_col="p_set")
    for status, df in matching.groupby("status"):
        logger.info(f"Charging points {status}: {len(df)}")

    # removed charging points
    for name in matching.loc[matching.new.isna(), "existing"]:
        edisgo_obj.remove_component("load", name)
    # charging points in grid and scenario keep grid connection
    kept = matching.dropna(subset=["existing", "new"])
    edisgo_obj.topology._loads_df.loc[kept.existing, "p_set"] = kept.p_new.values
    park_to_edisgo_id = dict(zip(kept.new, kept.existing))
    # new charging parks
    for park_id in matching.loc[matching.status == STATUS_NEW, "new"]:
        park_to_edisgo_id[park_id] = _integrate_regon_charging_park(
            edisgo_obj, parks_gdf.loc[park_id]
        )

    integrated_parks = pd.Series(park_to_edisgo_id, dtype=object)
    # park IDs may have become float due to NaN values in the matching
    integrated_parks.index = integrated_parks.index.astype(parks_gdf.index.dtype)
    edisgo_obj.electromobility.integrated_charging_parks_df = pd.DataFrame(
        {"edisgo_id": integrated_parks}
    ).sort_index()
    edisgo_obj.electromobility.potential_charging_parks_gdf = parks_gdf.loc[
        :, ["ags", "use_case", "user_centric_weight", "geometry"]
    ]
    edisgo_obj.electromobility.charging_processes_df = charging_processes_from_regon(
        scenario=scenario,
        engine=engine,
        location_to_park=location_to_park,
        mode_parking_times=kwargs.get("mode_parking_times", "frugal"),
    )
    edisgo_obj.electromobility.simbev_config_df = simbev_config_from_regon(
        scenario=scenario, engine=engine
    )


def _regon_match_id(cps_df: pd.DataFrame) -> pd.Series:
    """
    ID to match charging points in the grid with reGon charging parks.

    Charging points with a source ID get it as ID, home charging points without
    source ID get "building_<building_id>".

    """
    match_id = pd.Series(np.nan, index=cps_df.index, dtype=object)
    if "source_id" in cps_df.columns:
        match_id = cps_df.source_id.astype(object).where(cps_df.source_id.notna())
    if "building_id" in cps_df.columns:
        home = match_id.isna() & cps_df.building_id.notna() & (cps_df.sector == "home")
        match_id[home] = "building_" + cps_df.loc[home, "building_id"].astype(
            "int64"
        ).astype(str)
    return match_id


def _regon_charging_parks(
    edisgo_obj: EDisGo, locations_gdf: gpd.GeoDataFrame, max_distance_home: float
):
    """
    Charging parks of reGon charging locations.

    Home charging locations in voltage level 7 are assigned to the nearest building
    of the grid within `max_distance_home` and aggregated per building, as done by
    ding0. The charging park of a building gets the smallest location ID of its
    locations as ID. All other locations, including home locations without building
    within `max_distance_home`, are charging parks of their own.

    Returns
    -------
    parks_gdf : :geopandas:`geopandas.GeoDataFrame<GeoDataFrame>`
        Index: charging park ID. Columns: ags, use_case (eDisGo sector),
        user_centric_weight, geometry (in the CRS of the grid), p_set in MW,
        voltage_level, building_id, source_id, location_use_case and match_id.
    location_to_park : :pandas:`pandas.Series<Series>`
        Charging park ID per location ID.

    """
    gdf = locations_gdf.assign(
        p_set=locations_gdf.charging_points
        * locations_gdf.average_charging_capacity
        / 1e3,
        building_id=np.nan,
    )
    unknown = sorted(set(gdf.use_case) - set(REGON_CHARGING_POINT_SECTORS))
    if unknown:
        raise ValueError(f"Unknown use cases of charging locations: {unknown}.")

    # assign home charging locations to nearest building
    loads = edisgo_obj.topology.loads_df.dropna(subset=["building_id"])
    buildings = loads.drop_duplicates("building_id")
    buses = edisgo_obj.topology.buses_df.loc[buildings.bus]
    buildings_gdf = gpd.GeoDataFrame(
        {"building_id": buildings.building_id.astype("int64").to_numpy()},
        geometry=gpd.points_from_xy(buses.x, buses.y),
        crs=edisgo_obj.topology.grid_district["srid"],
    ).to_crs(gdf.crs)
    is_home = gdf.use_case.isin(REGON_HOME_USE_CASES) & (gdf.voltage_level == 7)
    if is_home.any() and not buildings_gdf.empty:
        assigned = gpd.sjoin_nearest(
            gdf.loc[is_home, ["geometry"]],
            buildings_gdf,
            max_distance=max_distance_home,
            how="inner",
        )
        # in case of equal distance take building with smallest ID
        assigned = (
            assigned.rename_axis("location_id")
            .reset_index()
            .sort_values(["location_id", "building_id"])
            .drop_duplicates("location_id")
            .set_index("location_id")
        )
        gdf.loc[assigned.index, "building_id"] = assigned.building_id

    in_building = gdf.building_id.notna()
    location_to_park = pd.Series(gdf.index, index=gdf.index)
    location_to_park[in_building] = (
        gdf[in_building]
        .reset_index()
        .groupby("building_id")
        .location_id.transform("min")
        .to_numpy()
    )

    home = gdf[in_building].groupby(location_to_park[in_building])
    home_parks = gdf.loc[home.p_set.sum().index].assign(
        p_set=home.p_set.sum(), source_id=np.nan
    )
    home_parks["match_id"] = "building_" + home_parks.building_id.astype(
        "int64"
    ).astype(str)
    other_parks = gdf[~in_building].assign(
        source_id="charging_location_" + gdf[~in_building].index.astype(str)
    )
    other_parks["match_id"] = other_parks.source_id

    parks_gdf = pd.concat([home_parks, other_parks]).sort_index()
    parks_gdf = parks_gdf.assign(
        ags=0,
        location_use_case=parks_gdf.use_case,
        use_case=parks_gdf.use_case.map(REGON_CHARGING_POINT_SECTORS),
        user_centric_weight=np.nan,
    )
    parks_gdf = parks_gdf.rename_axis(None).to_crs(
        edisgo_obj.topology.grid_district["srid"]
    )
    return parks_gdf, location_to_park


def _integrate_regon_charging_park(edisgo_obj: EDisGo, park: pd.Series) -> str:
    """Integrates a new reGon charging park and returns its name in the grid."""
    attributes = {
        "sector": park.use_case,
        "use_case": park.location_use_case,
        "p_set": park.p_set,
    }
    if pd.notna(park.building_id):
        # home charging park is connected to the bus of its building, as in ding0
        loads_df = edisgo_obj.topology.loads_df
        bus = loads_df.loc[loads_df.building_id == park.building_id, "bus"].iat[0]
        return edisgo_obj.topology.add_load(
            bus=bus,
            type="charging_point",
            building_id=int(park.building_id),
            **attributes,
        )
    return edisgo_obj.integrate_component_based_on_geolocation(
        comp_type="charging_point",
        geolocation=park.geometry,
        voltage_level=int(park.voltage_level),
        add_ts=False,
        source_id=park.source_id,
        **attributes,
    )


def _query_regon_charging_locations(
    edisgo_obj: EDisGo, scenario: str, engine: Engine
) -> gpd.GeoDataFrame:
    """Query the reGon charging locations of the grid."""
    config = Config()
    (charging_location,) = config.import_tables_from_oep(
        engine, ["egon_ev_mit_lgv_charging_location"], "demand"
    )

    with session_scope_egon_data(engine) as session:
        srid = get_srid_of_db_table(session, charging_location.geom)
        query = session.query(
            charging_location.location_id,
            charging_location.use_case,
            charging_location.charging_points,
            charging_location.average_charging_capacity,
            charging_location.voltage_level,
            charging_location.geom,
        ).filter(
            charging_location.scenario == scenario,
            charging_location.mv_grid_id == edisgo_obj.topology.id,
        )

        return gpd.read_postgis(
            sql=query.statement,
            con=query.session.bind,
            geom_col="geom",
            crs=f"EPSG:{srid}",
            index_col="location_id",
        ).rename_geometry("geometry")


def charging_processes_from_regon(
    scenario: str,
    engine: Engine,
    location_to_park: pd.Series,
    mode_parking_times: str = "frugal",
) -> pd.DataFrame:
    """
    Gets :attr:`~.network.electromobility.Electromobility.charging_processes_df`
    of the given reGon charging locations.

    Parameters
    ----------
    scenario : str
        reGon scenario, see :func:`import_electromobility_from_regon`.
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.
    location_to_park : :pandas:`pandas.Series<Series>`
        Charging park ID (values) per charging location ID (index). Only charging
        processes of these locations are imported.
    mode_parking_times : str
        If "frugal", only charging processes with a charging demand are imported.
        Default: "frugal".

    Returns
    --------
    :pandas:`pandas.DataFrame<DataFrame>`
        See :attr:`~.network.electromobility.Electromobility.charging_processes_df`
        for more information. Column use_case contains the eDisGo sector of the
        charging process, see :attr:`REGON_CHARGING_POINT_SECTORS`.

    """
    df = _query_regon_charging_processes(
        scenario=scenario,
        engine=engine,
        location_ids=location_to_park.index.tolist(),
        mode_parking_times=mode_parking_times,
    )
    unknown = sorted(set(df.use_case) - set(REGON_CHARGING_POINT_SECTORS))
    if unknown:
        raise ValueError(f"Unknown use cases of charging processes: {unknown}.")

    return sort_charging_processes(
        df.assign(
            ags=0,
            use_case=df.use_case.map(REGON_CHARGING_POINT_SECTORS),
            park_time_timesteps=df.park_end_timesteps - df.park_start_timesteps + 1,
            charging_park_id=df.location_id.map(location_to_park),
            charging_point_id=np.nan,
        )
        .drop(columns="location_id")
        .astype(DTYPES["charging_processes_df"])
    )


def _query_regon_charging_processes(
    scenario: str,
    engine: Engine,
    location_ids: list,
    mode_parking_times: str = "frugal",
) -> pd.DataFrame:
    """Query the charging processes of reGon charging locations."""
    from sqlalchemy import func

    config = Config()
    location_events, trip = config.import_tables_from_oep(
        engine,
        ["egon_ev_mit_lgv_location_events", "egon_ev_mit_lgv_trip"],
        "demand",
    )

    with session_scope_egon_data(engine) as session:
        events = (
            session.query(
                location_events.location_id,
                func.unnest(location_events.event_ids).label("event_id"),
            )
            .filter(
                location_events.scenario == scenario,
                location_events.location_id.in_(location_ids),
            )
            .subquery()
        )
        query = (
            session.query(
                events.c.location_id,
                trip.ev_id.label("car_id"),
                trip.use_case,
                trip.location.label("destination"),
                trip.charging_capacity_nominal.label("nominal_charging_capacity_kW"),
                trip.charging_capacity_grid.label("grid_charging_capacity_kW"),
                trip.charging_demand.label("chargingdemand_kWh"),
                trip.park_start.label("park_start_timesteps"),
                trip.park_end.label("park_end_timesteps"),
            )
            .join(events, trip.event_id == events.c.event_id)
            .filter(trip.scenario == scenario)
        )
        if mode_parking_times == "frugal":
            query = query.filter(trip.charging_demand > 0)

        return pd.read_sql(sql=query.statement, con=query.session.bind)


def simbev_config_from_regon(scenario: str, engine: Engine) -> pd.DataFrame:
    """
    Gets :attr:`~.network.electromobility.Electromobility.simbev_config_df` of a
    reGon scenario from ``demand.egon_ev_mit_lgv_metadata``.

    Columns regio_type, grid_timeseries and grid_timeseries_by_usecase are not
    given in reGon-data and set to NaN.

    """
    config = _query_regon_simbev_config(scenario=scenario, engine=engine)
    if isinstance(config, str):
        config = json.loads(config)
    basic = config["config"]["basic"]
    start_date = pd.Timestamp(basic["start_date"])
    end_date = pd.Timestamp(basic["end_date"])
    return pd.DataFrame(
        {
            "regio_type": [np.nan],
            "eta_cp": [float(basic["eta_cp"])],
            "stepsize": [int(basic["stepsize"])],
            "start_date": [start_date],
            "end_date": [end_date],
            "soc_min": [float(basic["soc_min"])],
            "grid_timeseries": [np.nan],
            "grid_timeseries_by_usecase": [np.nan],
            "days": [(end_date - start_date).days + 1],
        }
    )


def _query_regon_simbev_config(scenario: str, engine: Engine):
    """Query the SimBEV configuration of a reGon scenario."""
    config = Config()
    (metadata,) = config.import_tables_from_oep(
        engine, ["egon_ev_mit_lgv_metadata"], "demand"
    )

    with session_scope_egon_data(engine) as session:
        row = (
            session.query(metadata.simbev_config)
            .filter(metadata.scenario == scenario)
            .first()
        )
    if row is None:
        raise ValueError(
            f"No SimBEV configuration found in demand.egon_ev_mit_lgv_metadata for "
            f"scenario '{scenario}'."
        )
    return row[0]


#: Demand columns of the reGon HGV charging sites and the profile (sector in
#: ``demand.egon_ev_hgv_profile``) each demand is distributed over the year with,
#: per location type of the charging site.
REGON_HGV_PROFILES = {
    "depot": {
        "el_demand_N2_mwh": "hgv_depot_n2",
        "el_demand_N3_mwh": "hgv_depot_n3",
        "el_demand_N3S_mwh": "hgv_depot_n3s",
    },
    "highway": {
        "el_demand_day_mwh": "hgv_highway_day",
        "el_demand_night_mwh": "hgv_highway_night",
    },
}


def import_hgv_charging_from_regon(
    edisgo_obj: EDisGo,
    scenario: str,
    engine: Engine,
    timeindex: pd.DatetimeIndex | None = None,
) -> list[str]:
    """
    Imports and integrates HGV charging sites of a reGon scenario.

    Each charging site of the grid in ``demand.egon_ev_hgv_charging_site`` is
    integrated as one charging point with its aggregated nominal power
    (`p_set_aggregated_mw`) and the voltage level given in the database, using
    :attr:`~.EDisGo.integrate_component_based_on_geolocation`. As done by eDisGo
    for other components, charging sites in voltage level 3 and above are not part
    of the distribution grid and are not imported. Charging sites in voltage level 4
    are connected to the MV station.

    The charging points get the sector "hpc", as bus depots in ding0, the use case
    "hgv_depot" or "hgv_highway" and the source ID "hgv_charging_site_<site_id>".
    HGV charging is not flexible. Its active power time series is set in this
    function: the annual demand of the site per vehicle class (depots) or per day
    and night (highway) times the respective normalised profile in
    ``demand.egon_ev_hgv_profile``. Reactive power is set to 0 Mvar. The charging
    points are not part of :attr:`~.EDisGo.electromobility` and therefore not
    changed by :attr:`~.EDisGo.apply_charging_strategy`.

    Parameters
    ----------
    edisgo_obj : :class:`~.EDisGo`
    scenario : str
        Scenario for which to import HGV charging sites. Possible options are
        'reGon2037' and 'reGon2045'. There is no HGV charging in 'status2024'.
    engine : :sqlalchemy:`sqlalchemy.Engine<sqlalchemy.engine.Engine>`
        Database engine.
    timeindex : :pandas:`pandas.DatetimeIndex<DatetimeIndex>` or None
        Time steps to set time series for. See parameter `timeindex` in
        :func:`~.io.timeseries_import.electricity_demand_oedb` for more information.

    Returns
    -------
    list(str)
        Names of the integrated charging points in
        :attr:`~.network.topology.Topology.loads_df`.

    """
    from edisgo.io.timeseries_import import _timeindex_helper_func

    if scenario not in REGON_SCENARIOS:
        raise ValueError(
            f"Scenario '{scenario}' is not a reGon scenario. Possible options are "
            f"{list(REGON_SCENARIOS)}."
        )
    sites_gdf = _query_regon_hgv_charging_sites(edisgo_obj, scenario, engine)
    unknown = sorted(set(sites_gdf.location_type) - set(REGON_HGV_PROFILES))
    if unknown:
        raise ValueError(f"Unknown location types of HGV charging sites: {unknown}.")
    if sites_gdf.empty:
        logger.info("No HGV charging sites in the grid.")
        return []
    profiles_df = _query_regon_hgv_profiles(scenario, engine)
    timeindex, timeindex_full = _timeindex_helper_func(edisgo_obj, timeindex)

    sites_gdf = sites_gdf.to_crs(edisgo_obj.topology.grid_district["srid"])
    names = []
    active_power = {}
    for site_id, site in sites_gdf.iterrows():
        name = edisgo_obj.integrate_component_based_on_geolocation(
            comp_type="charging_point",
            geolocation=site.geometry,
            voltage_level=int(site.voltage_level),
            add_ts=False,
            p_set=site.p_set_aggregated_mw,
            sector="hpc",
            use_case=f"hgv_{site.location_type}",
            source_id=f"hgv_charging_site_{site_id}",
        )
        names.append(name)
        # annual demand in MWh times profile normalised to 1 gives power in MW
        demand = site[list(REGON_HGV_PROFILES[site.location_type])].fillna(0.0)
        active_power[name] = (
            profiles_df.loc[:, demand.index.map(REGON_HGV_PROFILES[site.location_type])]
            .to_numpy()
            .dot(demand.to_numpy(dtype=float))
        )
    active_power_df = pd.DataFrame(active_power, index=timeindex_full).loc[timeindex]
    edisgo_obj.timeseries.add_component_time_series(
        "loads_active_power", active_power_df
    )
    edisgo_obj.timeseries.add_component_time_series(
        "loads_reactive_power",
        pd.DataFrame(0.0, index=active_power_df.index, columns=names),
    )
    p_total = sites_gdf.p_set_aggregated_mw.sum()
    logger.info(f"{len(names)} HGV charging sites with {p_total:.2f} MW integrated.")
    return names


def _query_regon_hgv_charging_sites(
    edisgo_obj: EDisGo, scenario: str, engine: Engine
) -> gpd.GeoDataFrame:
    """Query the reGon HGV charging sites of the grid in voltage level 4 to 7."""
    config = Config()
    (charging_site,) = config.import_tables_from_oep(
        engine, ["egon_ev_hgv_charging_site"], "demand"
    )
    demand_columns = [
        col for profiles in REGON_HGV_PROFILES.values() for col in profiles
    ]

    with session_scope_egon_data(engine) as session:
        srid = get_srid_of_db_table(session, charging_site.geom)
        query = session.query(
            charging_site.site_id,
            charging_site.location_type,
            charging_site.voltage_level,
            charging_site.p_set_aggregated_mw,
            *[getattr(charging_site, col) for col in demand_columns],
            charging_site.geom,
        ).filter(
            charging_site.scenario == scenario,
            charging_site.mv_grid_id == edisgo_obj.topology.id,
            charging_site.voltage_level >= 4,
        )

        return gpd.read_postgis(
            sql=query.statement,
            con=query.session.bind,
            geom_col="geom",
            crs=f"EPSG:{srid}",
            index_col="site_id",
        ).rename_geometry("geometry")


def _query_regon_hgv_profiles(scenario: str, engine: Engine) -> pd.DataFrame:
    """
    Query the normalised hourly HGV charging profiles of a reGon scenario.

    Returns a dataframe with the time step (0 to 8759) as index and the profile
    sector (e.g. "hgv_depot_n2") as columns.

    """
    config = Config()
    (hgv_profile,) = config.import_tables_from_oep(
        engine, ["egon_ev_hgv_profile"], "demand"
    )

    with session_scope_egon_data(engine) as session:
        rows = (
            session.query(hgv_profile.sector, hgv_profile.profile)
            .filter(hgv_profile.scenario == scenario)
            .all()
        )
    return pd.DataFrame({sector: profile for sector, profile in rows})
