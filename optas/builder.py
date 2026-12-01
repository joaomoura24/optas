"""! @brief The optimization builder class is defined."""

import casadi as cs
from .sx_container import SXContainer
from .spatialmath import arrayify_args, ArrayType, CasADiArrayType
from .optimization import Optimization
from .models import Model, TaskModel, RobotModel
from typing import List, Union


class OptimizationBuilder:
    """! OptimizationBuilder allows you to build/specify an optimization problem."""

    def __init__(
        self,
        T: int,
        robots: Union[None, RobotModel, List[RobotModel]] = None,
        tasks: Union[None, TaskModel, List[TaskModel]] = None,
        derivs_align: bool = False,
    ):
        """! OptimizationBuilder constructor.

        @param T Number of time steps for the trajectory.
        @param robots A robot model or a list of robot models.
        @param tasks A task model or a list of task models.
        @param derivs_align When true, the time derivatives align for each time step. Default is False.
        @return An instance of the OptimizationBuilder class.
        """

        # Input check
        assert T > 0, f"T must be strictly positive"

        robots = [] if robots is None else robots
        if not isinstance(robots, list):
            robots = [robots]  # allow user to pass a single robot

        tasks = [] if tasks is None else tasks
        if not isinstance(tasks, list):
            tasks = [tasks]  # allow user to pass a single task

        # Class attributes

        ## Number of time steps for the trajectory.
        self.T = T

        ## List of models.
        self._models = robots + tasks

        ## When true, the time derivatives align for each time step.
        self.derivs_align = derivs_align

        # Ensure T is sufficiently large
        if not derivs_align and len(self._models) > 0:
            # Get max time deriv
            all_time_derivs = []
            for m in self._models:
                all_time_derivs += m.time_derivs
            max_time_deriv = max(all_time_derivs)

            # Check T is large enough
            Tmin = max_time_deriv + 1
            assert T >= Tmin, f"T={T} is too low, it should be at least {Tmin}"

        model_names = [m.get_name() for m in self._models]
        is_unique_names = len(model_names) == len(set(model_names))
        assert is_unique_names, "each model should have a unique name"

        # Setup containers for decision variables, parameters, cost terms, ineq/eq constraints

        ## SXContainer containing decision variables.
        self._decision_variables = SXContainer()

        ## SXContainer containing parameters.
        self._parameters = SXContainer()

        ## SXContainer containing the cost terms.
        self._cost_terms = SXContainer()

        ## SXContainer containing the linear equality constraints.
        self._lin_eq_constraints = SXContainer()

        ## SXContainer containing the linear inequality constraints.
        self._lin_ineq_constraints = SXContainer()

        ## SXContainer containing the inequality constraints.
        self._ineq_constraints = SXContainer()

        ## SXContainer containing the equality constraints.
        self._eq_constraints = SXContainer()

        ## Every constraint as (lower, expression, upper), in the order added: one row
        ## per equality and per bound constraint (see Optimization.specify_bounded_constraints).
        self._constraint_rows = {}

        # Setup decision variables and parameters
        for model in self._models:
            for d in model.time_derivs:
                Tm = T if model.T is None else model.T  # a model can set its own T
                t = Tm - d if not derivs_align else Tm
                self.add_decision_variables(
                    model.state_name(d), model.dim, t, model.is_discrete
                )

    def get_model_names(self) -> List[str]:
        """! Return the names of each model.

        @return List of model names.
        """
        return [model.name for model in self._models]

    def get_model_index(self, name: str) -> int:
        """! Return the index of the model in the list of models.

        @param name Name of the model.
        @return Index of the model in the list of models.
        """
        return self.get_model_names().index(name)

    def get_model(self, name: str) -> Model:
        """! Return the model with given name.

        @param name Name of the model.
        @return A task or robot model.
        """
        return self._models[self.get_model_index(name)]

    def get_model_state(
        self, name: str, t: int, time_deriv: int = 0
    ) -> CasADiArrayType:
        """! Get the model state at a given time.

        @param name Name of the model.
        @param t Index of the desired state.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.)
        @return The state vector where dim is the model dimension.
        """
        states = self.get_model_states(name, time_deriv)
        return states[:, t]

    def get_model_states(self, name: str, time_deriv: int = 0) -> CasADiArrayType:
        """! Get the full state trajectory for a given model.

        @param name Name of the model.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.).
        @return The state vector where dim is the model dimension, and T is the number of time-steps in the trajectory.
        """
        model = self.get_model(name)
        assert (
            time_deriv in model.time_derivs
        ), f"model '{name}', was not specified with time derivative to order {time_deriv}"
        return self._decision_variables[model.state_name(time_deriv)]

    def _x(self) -> CasADiArrayType:
        """! Return the decision variables as a casadi.SX vector.

        @return Symbolic decision variables.
        """
        return self._decision_variables.vec()

    def _p(self) -> CasADiArrayType:
        """! Return the parameters as a casadi.SX vector.

        @return Symbolic parameters.
        """
        return self._parameters.vec()

    def _is_linear_in_x(self, y: cs.SX) -> cs.DM:
        """! Returns true DM(1) if y is a linear function of the decision variables, false DM(0) otherwise.

        @param y Symbolic function of interest.
        @return True if y is linear in x.
        """
        return cs.is_linear(y, self._x())

    def _cost(self) -> CasADiArrayType:
        """! Returns the cost function.

        @return The symbolic cost function.
        """
        return cs.sum1(self._cost_terms.vec())

    def is_cost_quadratic(self) -> cs.DM:
        """! True DM(1) when cost function is quadratic in the decision variables, False DM(0) otherwise.

        @return Truth value if the cost function is quadratic or not.
        """
        return cs.is_quadratic(self._cost(), self._x())

    #
    # Upate optimization problem
    #

    def add_decision_variables(
        self, name: str, m: int = 1, n: int = 1, is_discrete: bool = False
    ) -> cs.SX:
        """! Add decision variables to the optimization problem.

        @param name Name of decision variable array.
        @param m Number of rows in decision variable array. Default is 1.
        @param n Number of columns in decision variable array. Default is 1.
        @param is_discret If true, then the decision variables are treated as discrete variables. Default is False.
        @return Array of the decision variables.
        """
        x = cs.SX.sym(name, m, n)
        self._decision_variables[name] = x
        if is_discrete:
            self._decision_variables.variable_is_discrete(name)
        return x

    def add_parameter(self, name: str, m: int = 1, n: int = 1) -> cs.SX:
        """! Add a parameter to the optimization problem.

        @param name Name of parameter array.
        @param m Number of rows in parameter array. Default is 1.
        @param n Number of columns in parameter array. Default is 1.
        @return Array of the parameters.
        """
        p = cs.SX.sym(name, m, n)
        self._parameters[name] = p
        return p

    @arrayify_args
    def add_cost_term(self, name: str, cost_term: cs.SX) -> None:
        """! Add cost term to the optimization problem.

        @param name Name for cost function.
        @param cost_term Cost term, must be an array with shape 1-by-1.
        """
        cost_term = cs.vec(cost_term)
        m, n = cost_term.shape
        assert m == 1 and n == 1, "cost term must be scalar"
        self._cost_terms[name] = cost_term

    @arrayify_args
    def add_geq_inequality_constraint(
        self, name: str, lhs: CasADiArrayType, rhs: Union[None, CasADiArrayType] = None
    ) -> None:
        """! Add the inequality constraint lhs >= rhs to the optimization problem.

        @param name Name for the constraint.
        @param lhs Left-hand side for the inequality constraint.
        @param rhs Right-hand side for the inequality constraint. If None, then it is replaced with the zero array with the same shape as lhs.
        """
        if rhs is None:
            rhs = cs.DM.zeros(*lhs.shape)
        self.add_leq_inequality_constraint(name, rhs, lhs)

    @arrayify_args
    def add_leq_inequality_constraint(
        self, name: str, lhs: CasADiArrayType, rhs: Union[None, CasADiArrayType] = None
    ) -> None:
        """! Add the inequality constraint lhs <= rhs to the optimization problem.

        @param name Name for the constraint.
        @param lhs Left-hand side for the inequality constraint.
        @param rhs Right-hand side for the inequality constraint. If None, then it is replaced with the zero array with the same shape as lhs.
        """
        if rhs is None:
            rhs = cs.DM.zeros(*lhs.shape)
        diff = rhs - lhs  # diff >= 0
        if self._is_linear_in_x(diff):
            self._lin_ineq_constraints[name] = diff
        else:
            self._ineq_constraints[name] = diff
        self._constraint_rows[name] = (0.0, diff, cs.inf)

    @arrayify_args
    def add_bound_inequality_constraint(
        self,
        name: str,
        lhs: CasADiArrayType,
        mid: CasADiArrayType,
        rhs: CasADiArrayType,
    ) -> None:
        """! Add the inequality constraint lhs <= mid <= rhs to the optimization problem.

        @param name Name for the constraint.
        @param lhs Left-hand side for the inequality constraint.
        @param mid Middle part of the inequality constraint.
        @param rhs Right-hand side for the inequality constraint.
        """
        self.add_leq_inequality_constraint(name + "_l", lhs, mid)
        self.add_leq_inequality_constraint(name + "_r", mid, rhs)
        x = self._x()
        if not (cs.depends_on(lhs, x) or cs.depends_on(rhs, x)):
            # One row lhs <= mid <= rhs instead of two (bounds may depend on parameters)
            del self._constraint_rows[name + "_l"], self._constraint_rows[name + "_r"]
            self._constraint_rows[name] = (lhs, mid, rhs)

    @arrayify_args
    def add_equality_constraint(
        self,
        name: str,
        lhs: CasADiArrayType,
        rhs: Union[None, CasADiArrayType] = None,
        reduce_constraint=False,
    ) -> None:
        """! Add the equality constraint lhs == rhs to the optimization problem.

        @param name Name for the constraint.
        @param lhs Left-hand side for the inequality constraint.
        @param rhs Right-hand side for the inequality constraint. If None, then it is replaced with the zero array with the same shape as lhs.
        @param reduce_constraint When True, the constraints are specified by ||lhs - rhs||^2 = 0. This has the effect of reducing the number of equality constraints in the problem. However, if the constraints are linear they will be treated as nonlinear. Default is False.
        """
        if rhs is None:
            rhs = cs.DM.zeros(*lhs.shape)
        diff = rhs - lhs  # diff == 0
        if reduce_constraint:
            diff = cs.sumsqr(diff)
        if self._is_linear_in_x(diff):
            self._lin_eq_constraints[name] = diff
        else:
            self._eq_constraints[name] = diff
        self._constraint_rows[name] = (0.0, diff, 0.0)

    #
    # Common constraints
    #

    def sphere_collision_avoidance_constraints(
        self, name, obstacle_names, link_names=None, base_link=None
    ) -> None:
        """! Add collision avoidance constraints, based on spherical representations attached to the robot links and placed in the world.

        @param name Name of the model.
        @param obstacle_names A list of strings with names of obstacles. For each object, parameters will be created with labels NAME_position (size 3) and NAME_radii (size 1) that represent the obstacle position and radius respectively.
        @param link_names The links you want to attach collision avoidance constraints onto; for each link a parameter is created with label NAME_radii (size 1). When None is passed, a sphere is attcahed to each link specified in the URDF.
        @param base_link Name of the base frame link. When None is passed, the root link in the URDF is used.
        """
        # Get model
        model = self.get_model(name)
        assert isinstance(model, RobotModel), "this method only applies to robot models"

        # Update base link
        if base_link is None:
            base_link = model.get_root_link()

        # Get model states
        Q = self.get_model_states(name)
        n = Q.shape[1]

        # Setup inks
        if link_names is None:
            link_names = model.link_names
        assert len(link_names), "at least one link should be named"
        links = {}
        for name in link_names:
            links[name] = (
                model.get_link_position_function(name, base_link),
                self.add_parameter(name + "_radii"),
            )

        # Setup obstacles
        assert len(obstacle_names), "at least one obstacle should be named"
        obstacles = {}
        for name in obstacle_names:
            obstacles[name] = (
                self.add_parameter(name + "_position", 3),
                self.add_parameter(name + "_radii"),
            )

        # Add constraints
        for t in range(n):
            q = Q[:, t]
            for link_name, (pos, linkrad) in links.items():
                p = pos(q)
                for obs_name, (obs, obsrad) in obstacles.items():
                    name = f"sphere_col_avoid_{t}_{link_name}_{obs_name}"
                    dist2 = cs.sumsqr(p - obs)
                    bnd2 = (linkrad + obsrad) ** 2
                    self.add_leq_inequality_constraint(name, bnd2, dist2)

    def integrate_model_states(
        self, name: str, time_deriv: int, dt: CasADiArrayType
    ) -> None:
        """! Integrates the model states over time.

        @param name Name of the model.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.).
        @param dt Integration time step. If the value is a scalar then the value is used as the time step for the trajectory. When an array is passed, it should have the correct length: ```n = T - (1 if derivs_align else time_deriv)``` where T is the model's number of time steps (its own T, or the one given to the builder) and derivs_align is the flag passed to the builder constructor.
        """

        def setup_integr_func(dim, n):
            """Returns an integration function where m is the state dimension,
            and n is the number of trajectory points.
            """
            xd = cs.SX.sym("xd", dim)
            x0 = cs.SX.sym("x0", dim)
            x1 = cs.SX.sym("x1", dim)
            dt = cs.SX.sym("dt")
            integr = cs.Function("integr", [x0, x1, xd, dt], [x0 + dt * xd - x1])
            return integr.map(n)

        # Extract model states
        model = self.get_model(name)
        xd = self.get_model_states(name, time_deriv)
        x = self.get_model_states(name, time_deriv - 1)

        if self.derivs_align:
            xd = xd[:, :-1]

        # Ensure dt is an 1-by-n array
        n = x.shape[1] - 1
        if isinstance(dt, (float, int)):
            dt = dt * cs.DM.ones(n)

        if isinstance(dt, (cs.DM, cs.SX)):
            dt = cs.vec(dt)
            if dt.shape[0] == 1:
                dt = dt * cs.DM.ones(n)

        dt = cs.vec(dt).T
        assert (
            dt.shape[1] == n
        ), f"The array for dt has an incorrect length, expected {n}, got {dt.shape[1]}"

        # Integrate states
        integr = setup_integr_func(model.dim, n)
        name = f"__integrate_model_states_{name}_{time_deriv}__"
        self.add_equality_constraint(name, integr(x[:, :-1], x[:, 1:], xd, dt))

    def enforce_model_limits(
        self,
        name: str,
        time_deriv: int = 0,
        lo: Union[None, CasADiArrayType] = None,
        up: Union[None, CasADiArrayType] = None,
        safe_frac=1.0,
    ) -> None:
        """! Enforce model limits.

        @param name Name of model.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.).
        @param lo Lower limits, if None then model limits specified in the model class are used.
        @param up Upper limits, if None then model limits specified in the model class are used.
        @param safe_frac When safe_frac < 1.0, the joint limits are reduced by a fraction of their original values.
        """
        assert (
            0.0 < safe_frac <= 1.0
        ), f"Given safe_frac '{safe_frac}' must be in range (0, 1]."
        x = self.get_model_states(name, time_deriv)
        xlo = lo
        xup = up
        if (xlo is None) or (xup is None):
            mlo, mup = self.get_model(name).get_limits(time_deriv)
            if xlo is None:
                xlo = mlo
            if xup is None:
                xup = mup
        if safe_frac < 1.0:
            mid = 0.5 * (xlo + xup)
            diff = xup - xlo
            small_diff = safe_frac * diff
            xlo_use = mid - 0.5 * small_diff
            xup_use = mid + 0.5 * small_diff
        else:
            xlo_use = xlo
            xup_use = xup
        n = f"__{name}_model_limit_{time_deriv}__"
        self.add_bound_inequality_constraint(n, xlo_use, x, xup_use)

    def initial_configuration(
        self, name: str, init: Union[None, CasADiArrayType] = None, time_deriv: int = 0
    ) -> None:
        """! Set initial configuration.

        @param name Name of model.
        @param init Initial configuration. If None is passed then this is assumed to be zero.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.). The default is 0.
        """
        t0 = 0
        x0 = self.get_model_state(name, t0, time_deriv=time_deriv)
        n = f"__{name}_initial_configuration_{time_deriv}__"
        self.add_equality_constraint(n, lhs=x0, rhs=init)  # init will be zero when None

    def fix_configuration(
        self, name: str, config: CasADiArrayType = None, time_deriv: int = 0, t: int = 0
    ) -> None:
        """! Fix configuration.

        @param name Name of model.
        @param config The configuration. When None is passed then it is considered to be zero.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.).
        @param t Index for the configuration in trajectory (by default this is the first element but it could also be the last for example in moving horizon estimation).
        """
        x0 = self.get_model_state(name, t, time_deriv=time_deriv)
        n = f"__{name}_fix_configuration_{time_deriv}_{t}__"
        self.add_equality_constraint(
            n, lhs=x0, rhs=config
        )  # config will be zero when None

    def fix_joints(
        self,
        name: str,
        joints: List[str],
        values: Union[float, ArrayType, CasADiArrayType],
        time_deriv: int = 0,
    ) -> None:
        """! Fix joints of a robot model to given values at every time step.

        For example on a robot with two arms and a shared torso: solve for the first arm and
        the torso, then fix them to that solution (passed as a parameter) to solve for the
        second arm.

        @param name Name of the robot model.
        @param joints Names of the joints to fix.
        @param values Values of the joints: a scalar, one value per joint, or one column per time step. It can depend on parameters.
        @param time_deriv The time-deriviative to fix (i.e. position is 0, velocity is 1, etc.). The default is 0.
        """
        model = self.get_model(name)
        if not isinstance(model, RobotModel):
            raise ValueError(f"model '{name}' is not a robot model")
        unknown = [j for j in joints if j not in model.actuated_joint_names]
        if unknown:
            raise ValueError(f"model '{name}' has no actuated joints {unknown}")
        if len(joints) == 0:
            return

        index = [model.get_actuated_joint_index(j) for j in joints]
        states = self.get_model_states(name, time_deriv)[index, :]
        if not isinstance(values, (cs.SX, cs.MX)):
            values = cs.DM(values)
        if values.numel() == 1:
            values = values * cs.DM.ones(*states.shape)
        elif values.shape == (states.shape[0], 1):
            values = cs.repmat(values, 1, states.shape[1])
        if values.shape != states.shape:
            raise ValueError(
                f"values for joints {joints} must be a scalar, of size {states.shape[0]}, "
                f"or of shape {states.shape}, got {values.shape}"
            )
        n = f"__{name}_fix_joints_{time_deriv}__"
        self.add_equality_constraint(n, lhs=states, rhs=values)

    #
    # Main build method
    #

    def build(self) -> Optimization:
        """! Build the optimization problem."""

        opt = Optimization(
            self._decision_variables,
            self._parameters,
            self._cost_terms,
            self._lin_eq_constraints,
            self._lin_ineq_constraints,
            self._eq_constraints,
            self._ineq_constraints,
            self._constraint_rows,
        )
        opt.set_models(self._models)

        return opt
