import numpy
import pulp
import pytest

from spopt.locate import PMedian
from spopt.locate.base import FacilityModelBuilder, SpecificationError

COST = numpy.array([[1.0, 5.0], [2.0, 4.0], [9.0, 3.0]])
WEIGHTS = numpy.array([10, 10, 10])
SOLVER = pulp.PULP_CBC_CMD(msg=False)


def capacitated(capacities):
    return PMedian.from_cost_matrix(
        COST, WEIGHTS, p_facilities=2, facility_capacities=numpy.array(capacities)
    )


def test_too_little_capacity_is_found_by_the_check():
    with pytest.raises(SpecificationError):
        capacitated([10, 10]).solve(SOLVER)


def test_elastic_capacity_solves_and_reports_the_shortfall():
    model = capacitated([10, 10])
    FacilityModelBuilder.add_elastic_capacity(model, 1000)
    model.solve(SOLVER)
    extra = [var.value() for var in model.extra_capacity_vars]
    assert sum(extra) == pytest.approx(10)


def test_elastic_capacity_unused_when_there_is_room():
    model = capacitated([30, 30])
    FacilityModelBuilder.add_elastic_capacity(model, 1000)
    model.solve(SOLVER)
    assert sum(var.value() for var in model.extra_capacity_vars) == 0


def test_elastic_capacity_survives_set_weights():
    model = capacitated([10, 10])
    FacilityModelBuilder.add_elastic_capacity(model, 1000)
    model.set_weights(numpy.array([20, 10, 10]))
    model.solve(SOLVER)
    assert sum(var.value() for var in model.extra_capacity_vars) == pytest.approx(20)


def test_elastic_capacity_needs_capacity_constraints():
    model = PMedian.from_cost_matrix(COST, WEIGHTS, p_facilities=2)
    with pytest.raises(AttributeError, match="Capacity constraints"):
        FacilityModelBuilder.add_elastic_capacity(model, 1)
