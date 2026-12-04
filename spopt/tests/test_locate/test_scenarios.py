import numpy
import pulp
import pytest

from spopt.locate import PMedian, ScenarioManager

COST = numpy.array(
    [
        [1.0, 6.0, 9.0],
        [2.0, 5.0, 8.0],
        [7.0, 2.0, 6.0],
        [9.0, 6.0, 1.0],
        [8.0, 7.0, 2.0],
    ]
)
WEIGHTS = numpy.array(
    [
        [10, 10, 10, 1, 1],
        [1, 1, 10, 10, 10],
        [5, 5, 5, 5, 5],
    ]
)
SOLVER = pulp.PULP_CBC_CMD(msg=False)


def open_sites(model):
    return [j for j, var in enumerate(model.fac_vars) if var.value() > 0.5]


def test_shared_allocations_give_the_plan_for_the_average():
    scenarios = ScenarioManager(
        lambda w: PMedian.from_cost_matrix(COST, w, p_facilities=2), WEIGHTS
    ).solve(SOLVER)
    average = PMedian.from_cost_matrix(COST, WEIGHTS.mean(axis=0), p_facilities=2)
    average.solve(SOLVER)
    assert scenarios.share_allocations
    assert open_sites(scenarios) == open_sites(average)
    assert scenarios.problem.objective.value() == pytest.approx(
        average.problem.objective.value()
    )


def test_scenario_costs_add_up_to_the_objective():
    probabilities = numpy.array([0.5, 0.3, 0.2])
    scenarios = ScenarioManager(
        lambda w: PMedian.from_cost_matrix(COST, w, p_facilities=2),
        WEIGHTS,
        probabilities=probabilities,
    ).solve(SOLVER)
    costs = [cost.value() for cost in scenarios.scenario_costs]
    assert probabilities @ costs == pytest.approx(scenarios.problem.objective.value())


def test_capacities_give_each_scenario_its_own_allocations():
    scenarios = ScenarioManager(
        lambda w: PMedian.from_cost_matrix(
            COST, w, p_facilities=2, facility_capacities=numpy.full(3, 25)
        ),
        WEIGHTS,
    )
    assert not scenarios.share_allocations
    names = scenarios.problem.constraints
    assert "p_facilities" in names
    assert all(f"capacity_0_s{s}" in names for s in range(3))
    scenarios.solve(SOLVER)
    for weights, z in zip(WEIGHTS, scenarios.scenario_assignments, strict=True):
        shares = numpy.array([[var.value() for var in row] for row in z])
        assert (weights @ shares <= 25 + 1e-6).all()


def test_minimax_can_be_built_on_the_scenario_costs():
    scenarios = ScenarioManager(
        lambda w: PMedian.from_cost_matrix(COST, w, p_facilities=1), WEIGHTS
    )
    worst = pulp.LpVariable("worst")
    scenarios.problem.setObjective(worst)
    for s, cost in enumerate(scenarios.scenario_costs):
        scenarios.problem += cost <= worst, f"worst_{s}"
    scenarios.solve(SOLVER)
    costs = [cost.value() for cost in scenarios.scenario_costs]
    assert worst.value() == pytest.approx(max(costs))


def test_probabilities_must_match_the_scenarios():
    with pytest.raises(ValueError, match="probability for each"):
        ScenarioManager(
            lambda w: PMedian.from_cost_matrix(COST, w, p_facilities=2),
            WEIGHTS,
            probabilities=numpy.array([0.5, 0.5]),
        )
