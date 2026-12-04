from collections.abc import Callable

import numpy as np
import pulp

from .base import LocateSolver


def _remap(expression, variables: dict) -> pulp.LpAffineExpression:
    """Rewrite an expression, swapping in ``variables`` by name."""
    return pulp.LpAffineExpression(
        [(variables.get(var.name, var), coef) for var, coef in expression.items()],
        constant=expression.constant,
    )


class ScenarioManager(LocateSolver):
    """
    Choose one set of facilities for several scenarios of demand.

    One model is built for each scenario, and the scenarios share the
    location decisions (``fac_vars``) of the first one. The objective is the
    expected cost across the scenarios. The cost of each scenario is kept in
    ``scenario_costs``, so that other objectives, such as minimax regret, can
    be built on the same model.

    If the models have no capacity constraints, the weights only change the
    objective, so the scenarios also share one set of allocations, and the
    model is no bigger than the model for one scenario. Otherwise, each
    scenario gets its own allocations and constraints, which are named with
    the scenario as a suffix, like ``capacity_3_s0``.

    Parameters
    ----------

    build : Callable
        A function that takes the weights for one scenario, and returns a
        built (but not solved) model, such as
        ``lambda w: PMedian.from_cost_matrix(cost, w, p_facilities=5)``.
    scenario_weights : numpy.ndarray
        The weight (demand) of each client in each scenario, of shape
        ``(n_scenarios, n_clients)``.
    probabilities : numpy.ndarray (default None)
        The probability of each scenario. If ``None``, every scenario is
        equally likely.
    name : str (default 'scenarios')
        The name of the problem.

    Attributes
    ----------

    problem : pulp.LpProblem
        The combined problem.
    fac_vars : list
        The location decisions, shared by every scenario.
    scenario_costs : list
        The cost of each scenario, as an expression in the model's variables.
    scenario_assignments : list
        The allocation variables of each scenario. If the allocations are
        shared, every scenario has the same ones.

    """

    def __init__(
        self,
        build: Callable,
        scenario_weights: np.ndarray,
        probabilities: np.ndarray = None,
        name: str = "scenarios",
    ):
        scenario_weights = np.atleast_2d(np.asarray(scenario_weights, dtype=float))
        n_scenarios = scenario_weights.shape[0]
        if probabilities is None:
            probabilities = np.full(n_scenarios, 1 / n_scenarios)
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.shape != (n_scenarios,):
            raise ValueError(
                f"Expected a probability for each of the {n_scenarios} scenarios."
            )

        first = build(scenario_weights[0])
        self.fac_vars = first.fac_vars
        shared = {var.name: var for var in self.fac_vars}
        self.share_allocations = not any(
            constraint.startswith("capacity_")
            for constraint in first.problem.constraints
        )
        self.scenario_costs = []
        self.scenario_assignments = []

        if self.share_allocations:
            problem = first.problem
            problem.name = name
            variables = problem.variablesDict()
            for s, weights in enumerate(scenario_weights):
                model = first if s == 0 else build(weights)
                self.scenario_costs.append(_remap(model.problem.objective, variables))
                self.scenario_assignments.append(getattr(first, "cli_assgn_vars", None))
        else:
            problem = pulp.LpProblem(name, first.problem.sense)
            for s, weights in enumerate(scenario_weights):
                model = first if s == 0 else build(weights)
                for var in model.problem.variables():
                    if var.name not in shared:
                        var.name = f"{var.name}_s{s}"
                for constraint_name, constraint in model.problem.constraints.items():
                    only_facilities = all(
                        var.name in shared for var, _ in constraint.items()
                    )
                    if only_facilities and s > 0:
                        continue
                    if not only_facilities:
                        constraint_name = f"{constraint_name}_s{s}"
                    problem += (
                        pulp.LpConstraint(
                            _remap(constraint, shared), sense=constraint.sense
                        ),
                        constraint_name,
                    )
                self.scenario_costs.append(_remap(model.problem.objective, shared))
                self.scenario_assignments.append(getattr(model, "cli_assgn_vars", None))

        problem.setObjective(
            pulp.lpSum(
                prob * cost
                for prob, cost in zip(probabilities, self.scenario_costs, strict=True)
            )
        )
        super().__init__(name, problem)
        self.probabilities = probabilities

    def solve(self, solver: pulp.LpSolver, raise_on_failure: bool = True):
        """
        Solve the combined model.

        Parameters
        ----------

        solver : pulp.LpSolver
            A solver supported by ``pulp``.
        raise_on_failure : bool (default True)
            If ``True``, raise ``NotSolvedError`` when the solve doesn't end
            with an optimal solution. If ``False``, return the model anyway,
            with its outcome in ``.status``.

        Returns
        -------

        spopt.locate.scenarios.ScenarioManager

        """
        self.problem.solve(solver)
        self.check_status(raise_on_failure)
        return self
