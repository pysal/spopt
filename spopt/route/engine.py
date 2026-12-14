import warnings

import numpy
import pandas
import requests
import shapely
from routingpy import OSRM, Valhalla
from sklearn import metrics

EARTH_RADIUS_M = 6_371_000


def build_specific_route(waypoints, return_durations=True, routing=None, **kwargs):
    """
    Parameters
    ----------
    waypoints : list, required
         A list of coordinate pairs between which to path a vehicular route.
         The coordinates are also expected as a list.
         e.g.: [[-6.2288162, 53.365756], [-6.2652379, 53.330686]].
    return_durations : boolean, required
         Set to ``True`` to return durations for each leg.
         Default is ``True``.
    routing : dictionary, optional
        Specifies which engine and associated parameters to utilize for the request.
        Supported engines:
            OSRM - Open Source Routing Machine

    Returns
    -------
    route_shape : geometry
        A linestring reflecting the shortest path between the inputed waypoints.
    leg_duration : numpy.array
        An array of the durations on each leg of the route.
    """
    engine = routing if routing is not None else kwargs.get("routing")
    try:
        if isinstance(engine, OSRM):
            directions = engine.directions(
                locations=waypoints, geometries="geojson", annotations=True
            )

        elif isinstance(engine, Valhalla):
            profile = kwargs.get("profile")
            directions = engine.directions(
                locations=waypoints,
                geometries="geojson",
                annotations=True,
                profile=profile,
            )
    except requests.exceptions.ConnectionError as err:
        warnings.warn(
            f"Could not reach the routing engine ({err}),"
            " so drawing the route as straight lines between stops.",
            stacklevel=2,
        )
        return build_specific_route(waypoints, return_durations=return_durations)
    if engine is None:
        route_shape = shapely.LineString(waypoints)
        leg_durations = numpy.zeros(len(waypoints) - 1)
    elif not isinstance(engine, (OSRM, Valhalla)):
        raise ValueError(f"Unsupported routing engine type: {type(engine)}")

    if isinstance(engine, (OSRM, Valhalla)):
        route_coords = directions.geometry  # List of (lon, lat)
        route_shape = shapely.LineString(route_coords)
        legs = directions.raw["routes"][0]["legs"]
        leg_durations = numpy.array([leg["duration"] for leg in legs])
        numpy.testing.assert_array_equal(len(legs), len(waypoints) - 1)

    if return_durations:
        return route_shape, leg_durations
    else:
        return route_shape


def build_route_table(demand_sites, candidate_depots, cost="distance", **kwargs):
    """
    Build distance and duration matrices between depots and clients.

    Parameters
    ----------
    demand_sites : list
        A list of coordinate pairs for clients, each also a list,
        e.g.: [[-6.2288162, 53.365756], [-6.2652379, 53.330686]].
    candidate_depots : list
        A list of coordinate pairs for depot(s), each also a list,
        e.g.: [[-6.2288162, 53.365756]].
    cost : str
        Which matrices to request from the routing engine: "distance",
        "duration" or "both". Default is "distance".

    Returns
    -------
    tuple of (distance_matrix, duration_matrix)
    """
    engine = kwargs.get("routing")
    routing_kws = kwargs.get("routing_kws", {})

    candidate_series = pandas.Series([tuple(coord) for coord in candidate_depots])
    demand_series = pandas.Series([tuple(coord) for coord in demand_sites])
    all_points = pandas.concat((candidate_series, demand_series)).reset_index(drop=True)

    if engine is None:
        # no engine is provided

        warnings.warn(
            "No routing engine provided, so using haversine distances"
            " and setting all durations to 0.",
            stacklevel=2,
        )

        coords_array = numpy.array(
            all_points.to_list(), dtype=float
        )  # needed for deg2rad
        distances = (
            metrics.pairwise_distances(
                numpy.fliplr(numpy.deg2rad(coords_array)),
                numpy.fliplr(numpy.deg2rad(coords_array)),
                metric="haversine",
            )
            * EARTH_RADIUS_M
        )
        durations = numpy.zeros_like(
            distances
        )  # set all durations to match distances (0)

    else:
        # engine is provided

        # Set annotation type
        if cost == "distance":
            annotations = ["distance"]
        elif cost == "duration":
            annotations = ["duration"]
        elif cost == "both":
            annotations = ["distance", "duration"]
        else:
            raise ValueError(f"Unsupported cost type '{cost}'")
        try:
            if isinstance(engine, OSRM):
                result = engine.matrix(
                    locations=all_points,
                    annotations=annotations,
                )

            elif isinstance(engine, Valhalla):
                profile = routing_kws.get("profile")
                print(f"routing profile: {profile}")
                result = engine.matrix(
                    locations=all_points, annotations=annotations, profile=profile
                )
        except requests.exceptions.ConnectionError as err:
            warnings.warn(
                f"Could not reach routing engine ({err}),"
                " so using haversine distances with duration zero.",
                stacklevel=2,
            )
            return build_route_table(demand_sites, candidate_depots, cost=cost)

        # Parse outputs
        distances = (
            numpy.asarray(result.distances).astype(float)
            if "distance" in annotations
            else None
        )
        durations = (
            numpy.asarray(result.durations).astype(float)
            if "duration" in annotations
            else None
        )

    return (distances, durations)
