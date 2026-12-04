import numpy
import pulp

from spopt.locate import PMedian

COST = numpy.array(
    [
        [1.0, 5.0, 9.0],
        [2.0, 4.0, 8.0],
        [9.0, 3.0, 1.0],
        [8.0, 6.0, 2.0],
    ]
)
WEIGHTS = numpy.array([10, 20, 30, 40])


def test_allocations_are_binary_by_default():
    model = PMedian.from_cost_matrix(COST, WEIGHTS, p_facilities=2)
    # pulp stores binary variables as integers between 0 and 1
    assert all(z.cat == pulp.LpInteger for z in model.cli_assgn_vars.flat)


def test_split_demand_makes_allocations_continuous():
    model = PMedian.from_cost_matrix(COST, WEIGHTS, p_facilities=2, split_demand=True)
    assert all(z.cat == pulp.LpContinuous for z in model.cli_assgn_vars.flat)
    assert all(z.upBound == 1 for z in model.cli_assgn_vars.flat)


def test_split_demand_gives_the_same_uncapacitated_solution():
    whole = PMedian.from_cost_matrix(COST, WEIGHTS, p_facilities=2)
    split = PMedian.from_cost_matrix(COST, WEIGHTS, p_facilities=2, split_demand=True)
    whole.solve(pulp.PULP_CBC_CMD(msg=False))
    split.solve(pulp.PULP_CBC_CMD(msg=False))
    assert whole.problem.objective.value() == split.problem.objective.value()


def test_split_demand_splits_a_client_when_capacity_binds():
    # site 0 can only take 25 of the 30 households nearest to it
    model = PMedian.from_cost_matrix(
        COST[:2],
        numpy.array([10, 20]),
        p_facilities=2,
        facility_capacities=numpy.array([25, 100, 100]),
        split_demand=True,
    )
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    shares = numpy.vectorize(pulp.value)(model.cli_assgn_vars)
    assert 0 < shares[1, 0] < 1
