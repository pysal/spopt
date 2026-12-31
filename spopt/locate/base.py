# ruff: noqa: B009, B010

from abc import abstractmethod
from typing import TypeVar

import numpy as np
import pulp

from ..BaseClass import BaseSpOptExactSolver

# https://coin-or.github.io/pulp/technical/constants.html#pulp.constants.LpStatus
STATUS_CODES = {
    1: "Optimal",
    0: "Not Solved",
    -1: "Infeasible",
    -2: "Unbounded",
    -3: "Undefined",
}


class SpecificationError(pulp.PulpError):
    pass


class NotSolvedError(RuntimeError):
    """
    Raised when a model's solve doesn't end with an optimal solution.

    The model is kept as ``.model``, and the solve status (such as
    ``"Infeasible"``) as ``.status``, so that the model can be examined.
    """

    def __init__(self, msg: str, model, status: str):
        super().__init__(msg)
        self.model = model
        self.status = status


class LocateSolver(BaseSpOptExactSolver):
    """Base class for the ``locate`` package."""

    def __init__(self, name: str, problem: pulp.LpProblem):
        self.name = name
        self.problem = problem
        self.aij = np.array([[]])

    def add_constraint(self, constraint: pulp.LpConstraint, name: str):
        """
        Add a constraint of your own to the model, with a name.

        For example, to make sure that at least one of sites 3, 4 and 5 is
        open in a ``PMedian``:

        >>> model.add_constraint(
        ...     pulp.lpSum(model.fac_vars[j] for j in [3, 4, 5]) >= 1,
        ...     "one_in_the_north",
        ... )

        Parameters
        ----------
        constraint : pulp.LpConstraint
            The constraint, written in the model's decision variables.
        name : str
            A name for the constraint, which must not already be used. The
            constraint can be found again with ``problem.constraints[name]``.

        Returns
        -------
        The model, so that calls can be chained.
        """
        if name in self.problem.constraints:
            raise ValueError(f"The model already has a constraint named {name!r}.")
        self.problem += constraint, name
        return self

    @abstractmethod
    def solve(self, solver: pulp.LpSolver):
        """
        Solve the optimization model.

        Parameters
        ----------

        solver : pulp.apis.LpSolver
            A solver supported by ``pulp``.

        Returns
        -------

        None

        """
        pass

    @property
    def status(self) -> str:
        """The status of the last solve, such as ``"Optimal"`` or ``"Infeasible"``."""
        return STATUS_CODES[self.problem.status]

    def check_status(self, raise_on_failure: bool = True) -> bool:
        """
        Check whether a model is solved.

        Parameters
        ----------
        raise_on_failure : bool (default True)
            If ``True``, raise ``NotSolvedError`` when the model is not solved.

        Returns
        -------
        bool
            ``True`` if the model is solved to optimality.

        """
        if self.problem.status == 1:
            return True
        if raise_on_failure:
            msg = (
                f"Model is not solved: {self.status}. "
                "See ``pulp.constants.LpStatus`` for more information."
            )
            raise NotSolvedError(msg, self, self.status)
        return False


class BaseOutputMixin:
    """Base Mixin used by all models with clients."""

    def client_facility_array(self) -> None:
        """

        Create a 2D array storing **client to facility relationships** where each
        row represents a client and contains an array of facility indices
        with which it is associated. An empty facility array indicates
        the client is associated with no facility.

        Notes
        -----

        This function requires ``fac2cli`` attribute to work properly.
        This attribute is set using ``facility_client_array`` method
        which is located inside the model classes. When the ``solve``
        method is called with ``results=True`` it will be called automatically,
        if not, you have to call the method manually post-solve.

        """
        if hasattr(self, "fac2cli"):
            self.cli2fac = [[] for i in range(self.aij.shape[0])]

            for i in range(len(self.fac2cli)):
                for fac_site in self.fac2cli[i]:
                    self.cli2fac[fac_site].append(i)
        else:
            raise AttributeError(
                "The attribute `fac2cli` is not set. "
                "See `facility_client_array` method to set the attribute"
            )


class CoveragePercentageMixin:
    """
    Mixin to calculate the percentage of area covered.

    Notes
    -----

    This Mixin requires the ``n_cli_uncov`` attribute.
    This attribute is set using the ``uncovered_clients`` method which is located
    inside the model classes. When the ``solve`` method is called with ``results=True``
    it will already set automatically, if not, you have to call the method.

    """

    def uncovered_clients(self) -> None:
        """
        Calculate how many clients points are not covered.

        Notes
        -----

        This method requires ``fac2cli`` attribute to work properly.
        This attribute is set using ``facility_client_array`` method
        which is located inside the model classes. When the ``solve``
        method is called with ``results=True`` it will be called automatically,
        if not, you have to call the method manually post-solve.

        """

        if hasattr(self, "fac2cli"):
            set_cov = set()
            for i in range(len(self.fac2cli)):
                set_cov |= set(self.fac2cli[i])

            self.n_cli_uncov = self.aij.shape[0] - len(set_cov)
        else:
            raise AttributeError(
                "The attribute `fac2cli` is not set. See `facility_client_array` "
                "method to set the attribute."
            )

    def get_percentage(self):
        """Calculate the percentage of covered clients."""
        if hasattr(self, "n_cli_uncov"):
            self.perc_cov = (1 - (self.n_cli_uncov / self.aij.shape[0])) * 100.0
        else:
            raise AttributeError(
                "The attribute `n_cli_uncov` is not set. See `uncovered_clients` "
                "method to set the attribute."
            )


class MeanDistanceMixin:
    """
    Mixin to calculate the mean distance between demand and selected facility sites.
    """

    def get_mean_distance(self):
        """Calculate the mean distance."""
        self.mean_dist = self.problem.objective.value() / self.ai_sum


class BackupPercentageMixinMixin:
    """
    Mixin to calculate the percentage of clients being covered by
    more the one facility (*LSCP-B*).
    """

    def get_percentage(self):
        """Calculate the percentage of clients with backup."""
        self.backup_perc = (self.problem.objective.value() / len(self.cli_vars)) * 100.0


def is_chosen(var: pulp.LpVariable, tolerance: float = 1e-6) -> bool:
    """
    Whether a decision variable is "on" in a solution.

    Solvers often return values like ``1e-11`` where a variable should be
    exactly zero. So, a binary or integer variable counts as chosen when its
    value is above ``0.5``, and a continuous variable (for example, a share of
    a client's demand) when its value is above ``tolerance``.

    Parameters
    ----------
    var : pulp.LpVariable
        A solved decision variable.
    tolerance : float (default 1e-6)
        The smallest value that counts as chosen for a continuous variable.

    Returns
    -------
    bool

    """
    value = var.value()
    if value is None:
        return False
    if var.cat == pulp.LpContinuous:
        return value > tolerance
    return value > 0.5


T_FacModel = TypeVar("T_FacModel", bound=LocateSolver)


class FacilityModelBuilder:
    """Set facility location modeling variables and constraints."""

    @staticmethod
    def add_facility_integer_variable(
        obj: T_FacModel, range_facility: range, var_name: str
    ) -> None:
        """Facility integer decision variables.

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_facility : range
            The range of facility points.
        var_name : str
            A formatted string for the facility variable name.

        Returns
        -------

        None

        """
        fac_vars = [
            pulp.LpVariable(
                var_name.format(i=i), lowBound=0, upBound=1, cat=pulp.LpInteger
            )
            for i in range_facility
        ]

        setattr(obj, "fac_vars", fac_vars)

    @staticmethod
    def add_client_integer_variable(
        obj: T_FacModel, range_client: range, var_name: str
    ) -> None:
        """Client integer decision variables.

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_client : range
            The range of demand points.
        var_name : str
            A formatted string for the demand variable name.

        Returns
        -------

        None

        """
        cli_vars = [
            pulp.LpVariable(
                var_name.format(i=i), lowBound=0, upBound=1, cat=pulp.LpInteger
            )
            for i in range_client
        ]

        setattr(obj, "cli_vars", cli_vars)

    @staticmethod
    def add_client_assign_variable(
        obj: T_FacModel,
        range_client: range,
        range_facility: range,
        var_name: str,
        low_bound=0,
        up_bound=1,
        lp_category=pulp.LpBinary,
    ) -> None:
        """Client assignment integer decision variables (used for allocation).

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_client : range
            The range of demand points.
        range_facility : range
            The range of facility points.
        var_name : str
            A formatted string for the  client assignment variable name.
        low_bound : int (default 0)
            The lower bound for variable values. Set to ``None`` for no lower bound.
        up_bound : int (default 1)
            The upper bound for variable values. Set to ``None`` for no upper bound.
        lp_category : pulp.LpVariable
            The category this variable is in,
            ``pulp.LpBinary`` or ``pulp.LpContinuous``.

        Returns
        -------

        None

        """

        cli_assgn_vars = np.array(
            [
                [
                    pulp.LpVariable(
                        var_name.format(i=i, j=j),
                        lowBound=low_bound,
                        upBound=up_bound,
                        cat=lp_category,
                    )
                    for j in range_facility
                ]
                for i in range_client
            ]
        )

        setattr(obj, "cli_assgn_vars", cli_assgn_vars)

    @staticmethod
    def add_weight_continuous_variable(obj: T_FacModel) -> None:
        """Maximized minimum variable (p-center).

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.

        Returns
        -------

        None

        """
        weight_var = pulp.LpVariable("W", lowBound=0, cat=pulp.LpContinuous)

        setattr(obj, "weight_var", weight_var)

    @staticmethod
    def add_maximized_min_variable(obj: T_FacModel) -> None:
        """Maximized minimum variable (p-dispersion).

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.

        Returns
        -------

        None

        """
        big_d = pulp.LpVariable("D", lowBound=0, cat=pulp.LpContinuous)
        setattr(obj, "disperse_var", big_d)

    @staticmethod
    def add_set_covering_constraint(
        obj: T_FacModel,
        range_client: range,
        range_facility: range,
    ) -> None:
        """
        Create set covering constraints.

        ni0 * y0 + ni1 * y1 + ... + nij * yj >= 1

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_client : range
            The range of demand points.
        range_facility : range
            The range of facility points.

        Returns
        -------

        None

        """
        if hasattr(obj, "fac_vars"):
            fac_vars = getattr(obj, "fac_vars")
            model = getattr(obj, "problem")
            ni = getattr(obj, "aij")
            for i in range_client:
                model += (
                    pulp.lpSum([ni[i, j] * fac_vars[j] for j in range_facility]) >= 1,
                    f"cover_{i}",
                )
        else:
            raise AttributeError(
                "Before setting coverage constraints facility variables must be set."
            )

    @staticmethod
    def add_backup_covering_constraint(
        obj: T_FacModel,
        range_facility: range,
        range_client: range,
    ) -> None:
        """
        Create backup covering constraints.

        - u_i + ni0 * y_0 + ni1 * y_1 + ... + nij * y_j >= 1

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_facility : range
            The range of facility points.
        range_client : range
            The range of demand points.

        Returns
        -------

        None

        """
        if hasattr(obj, "fac_vars"):
            fac_vars = getattr(obj, "fac_vars")
            cli_vars = getattr(obj, "cli_vars")
            model = getattr(obj, "problem")
            ni = getattr(obj, "aij")
            for i in range_client:
                if sum(ni[i]) >= 2:
                    model += (
                        pulp.lpSum(
                            [int(ni[i, j]) * fac_vars[j] for j in range_facility]
                        )
                        >= 1 + 1 * cli_vars[i],
                        f"backup_cover_{i}",
                    )
                else:
                    model += (
                        pulp.lpSum(
                            [int(ni[i, j]) * fac_vars[j] for j in range_facility]
                        )
                        >= 1 + 0 * cli_vars[i],
                        f"backup_cover_{i}",
                    )
        else:
            raise AttributeError(
                "Before setting backup coverage constraints "
                "facility variables must be set."
            )

    @staticmethod
    def add_facility_constraint(obj: T_FacModel, p_facilities: int) -> None:
        """
        Create the facility constraint.

        y0 + y1 + ... + yj == p

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        p_facilities : int
            The number of facilities to be sited.

        Returns
        -------

        None

        """
        if hasattr(obj, "fac_vars"):
            fac_vars = getattr(obj, "fac_vars")
            model = getattr(obj, "problem")
            model += pulp.lpSum(fac_vars) == p_facilities, "p_facilities"
        else:
            raise AttributeError(
                "Before setting facility constraint facility variables must be set."
            )

    @staticmethod
    def add_predefined_facility_constraint(
        obj: T_FacModel,
        predefined_fac: np.ndarray,
        demand: np.ndarray = None,
        facility_capacity: np.ndarray = None,
    ) -> None:
        """
        Create predefined supply constraints.

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        predefined_fac : numpy.array
            A binary 1D array of service facilities that must appear in the
            solution. For example, consider 3 facilites ``['A', 'B', 'C']``.
            If facility ``'B'`` must be in the model solution, then the passed
            in array should be ``[0, 1, 0]``.
        demand : numpy.array (default None)
            A 1D array of service load or population demand.
        facility_capacity : numpy.array (default None)
            The capacity of each facility.

        Returns
        -------

        None

        """
        if predefined_fac.ndim == 2:
            n, k = predefined_fac.shape
            if k != 1:
                raise ValueError(
                    "predefined facilties array must only be "
                    "of shape (n_supply, 1) or (n_supply,)"
                )
            predefined_fac = predefined_fac.squeeze()

        n_predefined = len(predefined_fac)

        if hasattr(obj, "fac_vars"):
            fac_vars = getattr(obj, "fac_vars")
            n_facilities = len(fac_vars)

            if n_facilities > n_predefined:  # treat as indices
                dummies = np.zeros_like(fac_vars)
                dummies[predefined_fac] = 1
            elif n_facilities == n_predefined:  # treat as dummies
                dummies = predefined_fac.copy()
            else:
                raise ValueError(
                    "More preselected facilities were provided than supply sites. "
                    "Expected fewer preselected facilities than supply sites. Check"
                    " the shape of the predefined faciltiies & supply sites provided."
                )

            for i, dummy in enumerate(dummies):
                if dummy:
                    fac_vars[i].setInitialValue(1)
                    fac_vars[i].fixValue()

        else:
            raise AttributeError(
                "Before setting predefined facility constraints "
                "facility variables must be set."
            )

        # To add the capacity fulfill constraint
        if (
            (facility_capacity is not None)
            and hasattr(obj, "cli_assgn_vars")
            and hasattr(obj, "fac_vars")
        ):
            fac_vars = getattr(obj, "fac_vars")
            cli_vars = getattr(obj, "cli_assgn_vars")
            model = getattr(obj, "problem")

            for j in predefined_fac:
                model += (
                    pulp.lpSum(demand[i] * cli_vars[i, j] for i in range(len(cli_vars)))
                    == fac_vars[j] * facility_capacity[j],
                    f"fill_predefined_{j}",
                )

    @staticmethod
    def add_facility_capacity_constraint(
        obj: T_FacModel,
        dq_ni: np.ndarray,
        cl_ni: np.ndarray,
        range_client: range,
        range_facility: range,
    ) -> None:
        """
        Create the facility capacity constraints:

        Demand at :math:`i` multiplied by the fraction of demand :math:`i`
        assigned to facility :math:`j` must be less than or equal to the
        capacity at facility :math:`j`.

        :math:`a_i Z_{ij} \\leq C_j X_j`

        n1_1 * fac_var1 + n1_2 * fac_var1 + ... + nij * fac_varj >= dem_var[i]

        Parameters
        ----------

        obj: T_FacModel
            A bounded type of the ``LocateSolver`` class.
        dq_ni : numpy.array
            A 1D array that defines demand quantities for demand points.
        cl_ni : numpy.array
            A 1D array that defines capacity limits of facility points.
        range_client : range
            The range of demand points.
        range_facility : range
            The range of facility points.

        Returns
        -------

        None

        """
        if hasattr(obj, "fac_vars") and hasattr(obj, "cli_assgn_vars"):
            fac_vars = getattr(obj, "fac_vars")
            cli_assn_vars = getattr(obj, "cli_assgn_vars")
            model = getattr(obj, "problem")

            for j in range_facility:
                model += (
                    pulp.lpSum([dq_ni[i] * cli_assn_vars[i, j] for i in range_client])
                    <= cl_ni[j] * fac_vars[j],
                    f"capacity_{j}",
                )
        else:
            raise AttributeError(
                "Facility and client assignment variables must "
                "be set prior to adding facility capacity constraints."
            )

    @staticmethod
    def add_elastic_capacity(obj: T_FacModel, penalty: float) -> None:
        """
        Let every facility serve more than its capacity, at a cost.

        Each capacity constraint ``capacity_{j}`` gets a variable
        :math:`e_j \\geq 0` for the extra capacity at facility :math:`j`,

        :math:`a_i Z_{ij} \\leq C_j X_j + e_j`

        and ``penalty`` times each :math:`e_j` is added to the objective. A
        model with too little capacity can then be solved, and the solution
        shows where more capacity is needed.

        Parameters
        ----------
        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class, with capacity
            constraints already added.
        penalty : float
            The cost, in the units of the objective, of each unit of extra
            capacity.

        Returns
        -------
        None
        """
        model = getattr(obj, "problem")
        names = sorted(
            (name for name in model.constraints if name.startswith("capacity_")),
            key=lambda name: int(name.split("_")[-1]),
        )
        if not names:
            raise AttributeError(
                "Capacity constraints must be added before they can be made elastic."
            )
        extra = []
        for name in names:
            var = pulp.LpVariable(f"extra_{name}", lowBound=0)
            model.constraints[name].addInPlace(-var)
            extra.append(var)
        model.objective += penalty * pulp.lpSum(extra)
        setattr(obj, "extra_capacity_vars", extra)
        setattr(obj, "elastic_penalty", penalty)

    @staticmethod
    def add_client_demand_satisfaction_constraint(
        obj: T_FacModel,
        range_client: range,
        range_facility: range,
    ) -> None:
        """
        Create the client demand satisfaction constraints.

        Parameters
        ----------

        obj: T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_client : range
            The range of demand points.
        range_facility : range
            The range of facility points.

        Returns
        -------

        None

        """
        if hasattr(obj, "fac_vars") and hasattr(obj, "cli_assgn_vars"):
            cli_assn_vars = getattr(obj, "cli_assgn_vars")
            model = getattr(obj, "problem")
            aij = getattr(obj, "aij")

            for i in range_client:
                model += (
                    pulp.lpSum(
                        [int(aij[i, j]) * cli_assn_vars[i, j] for j in range_facility]
                    )
                    == 1,
                    f"satisfy_{i}",
                )
        else:
            raise AttributeError(
                "Facility and client assignment variables must be set "
                "prior to adding client demand satisfaction constraints."
            )

    @staticmethod
    def add_maximal_coverage_constraint(
        obj: T_FacModel,
        range_facility: range,
        range_client: range,
    ) -> None:
        """
        Create maximal coverage constraints:

        ni_1 * y1 + ni_2 * y1 + ... + nij * yj >= xi

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_facility : range
            The range of facility points.
        range_client : range
            The range of demand points.

        Returns
        -------

        None

        """
        if hasattr(obj, "fac_vars") and hasattr(obj, "cli_vars"):
            fac_vars = getattr(obj, "fac_vars")
            dem_vars = getattr(obj, "cli_vars")
            model = getattr(obj, "problem")
            ni = getattr(obj, "aij")

            for i in range_client:
                model += (
                    pulp.lpSum([ni[i][j] * fac_vars[j] for j in range_facility])
                    >= dem_vars[i],
                    f"cover_{i}",
                )
        else:
            raise AttributeError(
                "Before setting maximal coverage constraints facility "
                "and demand variables must be set."
            )

    @staticmethod
    def add_assignment_constraint(
        obj: T_FacModel,
        range_facility: range,
        range_client: range,
    ) -> None:
        """
        Create assignment constraints.

        x_i_0 + x_i_1 + ... + x_i_j == 1

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_facility : range
            The range of facility points.
        range_client : range
            The range of demand points.

        Returns
        -------

        None

        """
        if hasattr(obj, "cli_assgn_vars"):
            cli_assgn_vars = getattr(obj, "cli_assgn_vars")
            model = getattr(obj, "problem")

            for i in range_client:
                model += (
                    pulp.lpSum([cli_assgn_vars[i, j] for j in range_facility]) == 1,
                    f"assign_{i}",
                )
        else:
            raise AttributeError(
                "Before setting assignment constraints "
                "client assignment variables must be set."
            )

    @staticmethod
    def add_opening_constraint(
        obj: T_FacModel,
        range_facility: range,
        range_client: range,
    ) -> None:
        """
        Create opening constraints.

        y_j >= xi_j

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        range_facility : range
            The range of facility points.
        range_client : range
            The range of demand points.

        Returns
        -------

        None

        """
        if hasattr(obj, "cli_assgn_vars"):
            cli_assgn_vars = getattr(obj, "cli_assgn_vars")
            fac_vars = getattr(obj, "fac_vars")
            model = getattr(obj, "problem")

            from_dict = isinstance(cli_assgn_vars, dict)
            for i in range_client:
                for j in range_facility:
                    if from_dict and (i, j) not in cli_assgn_vars:
                        continue
                    model += fac_vars[j] - cli_assgn_vars[i, j] >= 0, f"open_{i}_{j}"
        else:
            raise AttributeError(
                "Before setting opening constraints "
                "client assignment variables must be set."
            )

    @staticmethod
    def add_minimized_maximum_constraint(
        obj: T_FacModel,
        cost_matrix: np.ndarray,
        range_facility: range,
        range_client: range,
    ) -> None:
        """
        Create minimized maximum constraints.

        xi_0 * di_0 + xi_1 * di_1 + ... + xi_j * di_j <= W

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        cost_matrix : numpy.array
            A cost matrix in the form of a 2D array between origins and destinations.
        range_facility : range
            The range of facility points.
        range_client : range
            The range of demand points.

        Returns
        -------

        None

        Notes
        -----

        See an explanation for the ``W`` variable in
        ``spopt.locate.base.add_weight_continuous_variable``

        """
        if hasattr(obj, "cli_assgn_vars") and hasattr(obj, "weight_var"):
            cli_assgn_vars = getattr(obj, "cli_assgn_vars")
            weight_var = getattr(obj, "weight_var")
            model = getattr(obj, "problem")

            for i in range_client:
                model += (
                    pulp.lpSum(
                        [
                            cli_assgn_vars[i, j] * cost_matrix[i, j]
                            for j in range_facility
                        ]
                    )
                    <= weight_var,
                    f"max_cost_{i}",
                )
        else:
            raise AttributeError(
                "Before setting minimized maximum constraints weight "
                "and client assignment variables must be set."
            )

    @staticmethod
    def add_p_dispersion_interfacility_constraint(
        obj: T_FacModel,
        cost_matrix: np.ndarray,
        range_facility: range,
    ) -> None:
        """
        Create p-dispersion interfacility distance constraints.

        dij + M (2 - y_0 - y_1) >= D

        Parameters
        ----------

        obj : T_FacModel
            A bounded type of the ``LocateSolver`` class.
        cost_matrix : numpy.array
            A cost matrix in the form of a 2D array between all facility points.
        range_facility : range
            The range of facility points.

        Returns
        -------

        None

        """
        if hasattr(obj, "disperse_var") and hasattr(obj, "fac_vars"):
            big_m = cost_matrix.max()
            model = getattr(obj, "problem")

            for i in range_facility:
                for j in range_facility:
                    if j <= i:
                        continue
                    else:
                        dij = cost_matrix[i, j]
                        model += (
                            pulp.lpSum(
                                [
                                    (
                                        dij
                                        + big_m
                                        * (2 - obj.fac_vars[i] - obj.fac_vars[j])
                                    )
                                ]
                            )
                            >= obj.disperse_var,
                            f"separate_{i}_{j}",
                        )
        else:
            raise AttributeError(
                "Before setting interfacility distance constraints dispersion "
                "objective value and facility assignment variables must be set."
            )
