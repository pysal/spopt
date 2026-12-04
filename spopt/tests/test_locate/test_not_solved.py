import numpy
import pulp
import pytest

from spopt.locate import LSCP, PMedian
from spopt.locate.base import NotSolvedError

COST = numpy.array([[1.0, 5.0], [9.0, 8.0]])


def test_infeasible_lscp_raises_not_solved_error_with_the_model():
    # client 1 is more than 5 from every site, so it can't be covered
    lscp = LSCP.from_cost_matrix(COST, 5)
    with pytest.raises(NotSolvedError) as error:
        lscp.solve(pulp.PULP_CBC_CMD(msg=False))
    assert error.value.status == "Infeasible"
    assert error.value.model is lscp


def test_not_solved_error_is_still_a_runtime_error():
    lscp = LSCP.from_cost_matrix(COST, 5)
    with pytest.raises(RuntimeError):
        lscp.solve(pulp.PULP_CBC_CMD(msg=False))


def test_raise_on_failure_false_returns_the_model_with_its_status():
    lscp = LSCP.from_cost_matrix(COST, 5)
    solved = lscp.solve(pulp.PULP_CBC_CMD(msg=False), raise_on_failure=False)
    assert solved is lscp
    assert lscp.status == "Infeasible"


def test_status_after_an_optimal_solve():
    model = PMedian.from_cost_matrix(COST, numpy.array([1, 1]), p_facilities=1)
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    assert model.status == "Optimal"
