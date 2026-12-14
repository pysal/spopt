from pathlib import Path

import geopandas as gpd
import numpy
import pandas
import pytest

from spopt.route import VRP

DATA_DIR = Path(__file__).resolve().parent / "data"


@pytest.fixture
def dublin_vrp():
    """The Dublin pubs problem: one depot, 550 pubs and six truck types."""
    trucks = pandas.DataFrame(
        [
            ["big", "lng", 2000, 280, 0.004, 0.50, 5],
            ["big", "electric", 2000, 480, 0.002, 0.50, 5],
            ["med", "lng", 800, 280 * 0.66, 0.0001, 0.63, 10],
            ["med", "electric", 800, 480 * 0.66, 0.004, 0.50, 10],
            ["smo", "lng", 400, 280 * 0.4, 0.002, 0.50, 20],
            ["smo", "electric", 400, 480 * 0.4, 0.0001, 0.63, 20],
        ],
        columns=[
            "namesize",
            "namefuel",
            "capacity",
            "fixed_cost",
            "cost_per_meter",
            "cost_per_minute",
            "n_truck",
        ],
    )
    gdf = gpd.read_file(DATA_DIR / "dublin-pubs.geojson")
    clients = gdf.iloc[1:, :].reset_index(drop=True)
    clients = clients.set_index(clients.osmid.astype(str))
    depot = gdf.iloc[0, :]

    m = VRP(
        depot_location=(depot.longitude.item(), depot.latitude.item()),
        depot_open=pandas.Timestamp("2030-01-02 07:00:00"),
        depot_close=pandas.Timestamp("2030-01-02 20:00:00"),
        depot_name=depot["name"],
    )
    m.add_clients(
        locations=clients.geometry,
        delivery=clients.demand,
        pickup=clients.supply,
        time_windows=None,
        service_times=(numpy.log(clients.demand) ** 2).astype(int),
    )
    m.add_trucks_from_frame(trucks)
    return m
