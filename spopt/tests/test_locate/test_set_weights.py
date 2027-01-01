import re

import numpy
import pulp
import pytest

from spopt.locate import KNearestPMedian, PMedian

COST = numpy.array(
    [
        [1.0, 5.0, 9.0],
        [2.0, 4.0, 8.0],
        [9.0, 3.0, 1.0],
        [8.0, 6.0, 2.0],
    ]
)
SOLVER = pulp.PULP_CBC_CMD(msg=False)


def solved(model):
    model.solve(SOLVER)
    allocations = [[var.varValue for var in row] for row in model.cli_assgn_vars]
    return model.problem.objective.value(), allocations


def test_set_weights_matches_a_fresh_build():
    old, new = numpy.array([10, 20, 30, 40]), numpy.array([40, 5, 5, 60])
    changed = PMedian.from_cost_matrix(COST, old, p_facilities=1).set_weights(new)
    fresh = PMedian.from_cost_matrix(COST, new, p_facilities=1)
    assert solved(changed)[0] == solved(fresh)[0]


def test_set_weights_updates_capacity_constraints():
    capacities = numpy.array([50, 50, 50])
    old, new = numpy.array([10, 10, 10, 10]), numpy.array([30, 30, 10, 10])
    changed = PMedian.from_cost_matrix(
        COST, old, p_facilities=2, facility_capacities=capacities
    ).set_weights(new)
    fresh = PMedian.from_cost_matrix(
        COST, new, p_facilities=2, facility_capacities=capacities
    )
    changed_cost, changed_shares = solved(changed)
    fresh_cost, _ = solved(fresh)
    assert changed_cost == fresh_cost
    load = new @ changed_shares
    assert (load <= capacities).all()


def test_set_weights_updates_mean_distance():
    model = PMedian.from_cost_matrix(COST, numpy.ones(4), p_facilities=3)
    model.set_weights(numpy.array([1, 1, 1, 5]))
    model.solve(SOLVER)
    assert model.mean_dist == model.problem.objective.value() / 8


def test_knearest_not_implemented():
    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "set_weights() is not available for KNearestPMedian, which "
            "rebuilds its model from its weights every time it is solved."
        ),
    ):
        knearest = KNearestPMedian(
            name="name",
            ai_sum=1,
            clients=numpy.array([]),
            facilities=numpy.array([]),
            weights=numpy.array([]),
            k_array=numpy.array([]),
            p_facilities=1,
        )
        knearest.set_weights(None)
