import numpy

from spopt.locate import LSCP, MCLP, PCenter, PMedian

COST = numpy.array([[1.0, 5.0, 9.0], [2.0, 4.0, 8.0], [9.0, 3.0, 1.0]])
WEIGHTS = numpy.array([10, 20, 30])


def test_pmedian_constraint_names():
    model = PMedian.from_cost_matrix(
        COST, WEIGHTS, p_facilities=2, facility_capacities=numpy.full(3, 100)
    )
    names = set(model.problem.constraints)
    assert {"p_facilities", "assign_0", "open_2_1", "capacity_1"} <= names


def test_capacity_constraint_can_be_found_by_name():
    model = PMedian.from_cost_matrix(
        COST, WEIGHTS, p_facilities=2, facility_capacities=numpy.full(3, 100)
    )
    capacity = model.problem.constraints["capacity_1"]
    assert capacity[model.fac_vars[1]] == -100


def test_coverage_and_center_constraint_names():
    assert "cover_0" in LSCP.from_cost_matrix(COST, 5).problem.constraints
    mclp = MCLP.from_cost_matrix(COST, WEIGHTS, 5, p_facilities=1)
    assert {"cover_0", "p_facilities"} <= set(mclp.problem.constraints)
    pcenter = PCenter.from_cost_matrix(COST, p_facilities=1)
    assert "max_cost_2" in pcenter.problem.constraints
