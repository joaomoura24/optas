import casadi as cs
from .models import Model
from .sx_container import SXContainer
from typing import Dict, List, Optional


class Optimization:
    """! Optimization problem built by OptimizationBuilder.

            min f(x, p)  subject to  lbcon(p) <= con(x, p) <= ubcon(p)
             x

    Each constraint is a set of rows of con: an equality has equal bounds, an inequality
    one infinite bound. CasADi solvers take this form and differentiate it themselves.
    """

    def __init__(
        self,
        decision_variables: SXContainer,
        parameters: SXContainer,
        cost_terms: SXContainer,
        constraint_rows: Optional[Dict] = None,
        models: Optional[List[Model]] = None,
    ):
        """! Initializer for the Optimization class.

        @param decision_variables SXContainer containing decision variables.
        @param parameters SXContainer containing parameters.
        @param cost_terms SXContainer containing cost terms.
        @param constraint_rows Dictionary of (lower, expression, upper) for each constraint, in the order added. The bounds are scalars or arrays of the expression's shape, and may depend on the parameters.
        @param models A list of the task and robot models.
        @return Instance of the Optimization class.
        """

        ## A list of the task and robot models.
        self.models = [] if models is None else models

        ## SXContainer containing decision variables.
        self.decision_variables = decision_variables

        ## SXContainer containing parameters.
        self.parameters = parameters

        ## SXContainer containing cost terms.
        self.cost_terms = cost_terms

        ## Dictionary of (lower, expression, upper) for each constraint.
        self.constraint_rows = {} if constraint_rows is None else dict(constraint_rows)

        ## Vectorized decision variables.
        self.x = decision_variables.vec()

        ## Vectorized parameters.
        self.p = parameters.vec()

        ## Number of decision variables.
        self.nx = decision_variables.numel()

        ## Number of parameters.
        self.np = parameters.numel()

        f = cs.sum1(cost_terms.vec())

        ## CasADi function that evaluates the objective function f(x, p).
        self.f = cs.Function("f", [self.x, self.p], [f])

        ## True when the cost is quadratic in x.
        self.quadratic_cost = bool(cs.is_quadratic(f, self.x))

        lo, con, hi = [], [], []
        for lower, expression, upper in self.constraint_rows.values():
            ones = cs.DM.ones(*expression.shape)  # scalar bounds apply to every element
            lo.append(cs.vec(lower * ones))
            con.append(cs.vec(expression))
            hi.append(cs.vec(upper * ones))
        lo, con, hi = [cs.vertcat(cs.SX(0, 1), *parts) for parts in (lo, con, hi)]

        ## CasADi function that evaluates all constraints as rows con(x, p).
        self.con = cs.Function("con", [self.x, self.p], [con])

        ## CasADi function that evaluates the lower bound of con, lbcon(p).
        self.lbcon = cs.Function("lbcon", [self.p], [lo])

        ## CasADi function that evaluates the upper bound of con, ubcon(p).
        self.ubcon = cs.Function("ubcon", [self.p], [hi])

        ## Number of constraint rows in con.
        self.ncon = con.numel()

    def has_discrete_variables(self) -> bool:
        """! True when at least one decision variable is discrete."""
        return self.decision_variables.has_discrete_variables()
