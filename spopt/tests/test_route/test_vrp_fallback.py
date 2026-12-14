import pytest
import shapely
from pyvrp.stop import MaxIterations
from routingpy import OSRM

# nothing listens on port 1, so every request to the engine fails to connect
UNREACHABLE_URL = "http://localhost:1"


def test_vrp_unreachable_engine_falls_back(dublin_vrp):
    m = dublin_vrp
    with pytest.warns(UserWarning, match="Could not reach"):
        m.solve(
            stop=MaxIterations(100),
            seed=1234,
            display=False,
            routing=OSRM,
            routing_kws={"base_url": UNREACHABLE_URL},
        )

    assert m.result_.is_feasible()
    assert len(m.stops_) == len(m.clients_)

    # without an engine there is no basis for travel times, so routes take only
    # as long as their service times
    for route in m.result_.best.routes():
        assert route.travel_duration() == 0
        assert route.duration() == route.service_duration()

    # routes are straight lines: depot, each stop in order, then back to the depot
    stops_per_route = m.stops_.groupby("route_name").size()
    for name, geom in zip(m.routes_.route_name, m.routes_.geometry, strict=True):
        assert len(shapely.get_coordinates(geom)) == stops_per_route[name] + 2
