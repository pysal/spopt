import os

import pytest
import shapely
from pyvrp.stop import MaxIterations
from routingpy import OSRM

OSRM_URL = os.environ.get("SPOPT_OSRM_URL")

pytestmark = pytest.mark.skipif(
    OSRM_URL is None,
    reason="needs SPOPT_OSRM_URL pointing at an OSRM server; see ci/osrm/serve.sh",
)


def test_vrp_osrm(dublin_vrp):
    m = dublin_vrp
    m.solve(
        stop=MaxIterations(100),
        seed=1234,
        display=False,
        routing=OSRM,
        routing_kws={"base_url": OSRM_URL},
    )

    assert m.result_.is_feasible()
    assert len(m.stops_) == len(m.clients_)

    # road travel takes time, unlike the haversine fallback
    assert (m.routes_.duration_min > 0).all()

    # routes follow the road network, not straight lines between stops
    stops_per_route = m.stops_.groupby("route_name").size()
    for name, geom in zip(m.routes_.route_name, m.routes_.geometry, strict=True):
        assert len(shapely.get_coordinates(geom)) > stops_per_route[name] + 2
