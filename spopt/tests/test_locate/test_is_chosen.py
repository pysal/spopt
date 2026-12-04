import numpy
import pulp

from spopt.locate import PMedian
from spopt.locate.base import is_chosen


def variable(value, cat):
    var = pulp.LpVariable("x", cat=cat)
    var.varValue = value
    return var


class TestIsChosen:
    def test_binary_noise_is_not_chosen(self):
        assert not is_chosen(variable(1e-11, pulp.LpBinary))
        assert is_chosen(variable(1 - 1e-11, pulp.LpBinary))

    def test_continuous_share_is_chosen(self):
        assert is_chosen(variable(0.25, pulp.LpContinuous))
        assert not is_chosen(variable(1e-11, pulp.LpContinuous))

    def test_unsolved_is_not_chosen(self):
        assert not is_chosen(variable(None, pulp.LpBinary))


def test_solver_noise_does_not_allocate_a_client_twice():
    cost = numpy.array([[1.0, 5.0], [5.0, 1.0], [2.0, 4.0]])
    model = PMedian.from_cost_matrix(cost, numpy.array([1, 1, 1]), p_facilities=2)
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    # imitate a solver that leaves a tiny value where there should be a zero
    model.cli_assgn_vars[0, 1].varValue = 1e-11
    model.facility_client_array()
    model.client_facility_array()
    assert [len(facilities) for facilities in model.cli2fac] == [1, 1, 1]
