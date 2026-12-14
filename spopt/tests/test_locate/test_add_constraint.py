import numpy
import pulp
import pytest

from spopt.locate import PMedian

COST = numpy.array([[1.0, 5.0, 9.0], [2.0, 4.0, 8.0], [9.0, 3.0, 1.0]])


def test_added_constraint_changes_the_solution():
    model = PMedian.from_cost_matrix(COST, numpy.ones(3), p_facilities=1)
    model.add_constraint(model.fac_vars[2] == 1, "keep_site_2")
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    assert model.fac_vars[2].value() == 1
    assert "keep_site_2" in model.problem.constraints


def test_names_must_be_new():
    model = PMedian.from_cost_matrix(COST, numpy.ones(3), p_facilities=1)
    model.add_constraint(model.fac_vars[0] <= 1, "site_0")
    with pytest.raises(ValueError, match="already has a constraint"):
        model.add_constraint(model.fac_vars[1] <= 1, "site_0")
