import os
import optas
import pytest
import pathlib


class Test_OptimizationBuilder:
    def test_init_null_input(self):
        with pytest.raises(TypeError):
            builder = optas.OptimizationBuilder()

    def test_init_no_models(self):
        T = 10
        builder = optas.OptimizationBuilder(T)
        assert builder.T == T
        assert len(builder._models) == 0
        assert builder.derivs_align == False

    def test_init_models(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        assert len(builder._models) == 1

        map_sx_container_label_to_expected_numel = {
            "_decision_variables": 30,
            "_parameters": 0,
            "_cost_terms": 0,
            "_lin_eq_constraints": 0,
            "_lin_ineq_constraints": 0,
            "_ineq_constraints": 0,
            "_eq_constraints": 0,
        }

        for label, expected_numel in map_sx_container_label_to_expected_numel.items():
            sx_container = getattr(builder, label)
            assert sx_container.numel() == expected_numel

    def test_get_model_names(self):
        T = 10
        task_model_1 = optas.TaskModel("test1", 3)
        task_model_2 = optas.TaskModel("test2", 4)
        builder = optas.OptimizationBuilder(T, tasks=[task_model_1, task_model_2])

        expected_model_names = ["test1", "test2"]
        model_names = builder.get_model_names()
        assert len(expected_model_names) == len(model_names)
        for name, expected_name in zip(model_names, expected_model_names):
            assert name == expected_name

    def test_get_model_index(self):
        T = 10
        task_model_1 = optas.TaskModel("test1", 3)
        task_model_2 = optas.TaskModel("test2", 4)
        builder = optas.OptimizationBuilder(T, tasks=[task_model_1, task_model_2])

        assert builder.get_model_index("test1") == 0
        assert builder.get_model_index("test2") == 1

    def test_get_model(self):
        T = 10
        task_model_1 = optas.TaskModel("test1", 3)
        task_model_2 = optas.TaskModel("test2", 4)
        builder = optas.OptimizationBuilder(T, tasks=[task_model_1, task_model_2])

        assert builder.get_model("test1") is task_model_1
        assert builder.get_model("test2") is task_model_2

    def test_get_model_state(self):
        T = 10
        task_model_1 = optas.TaskModel("test1", 3)
        task_model_2 = optas.TaskModel("test2", 4, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=[task_model_1, task_model_2])

        state = builder.get_model_state("test1", 0)
        assert isinstance(state, optas.SX)
        assert state.shape[0] == 3
        assert state.shape[1] == 1

        state = builder.get_model_state("test2", 0, time_deriv=1)
        assert isinstance(state, optas.SX)
        assert state.shape[0] == 4
        assert state.shape[1] == 1

    def test_get_model_states(self):
        T = 10
        derivs_align = False
        task_model_1 = optas.TaskModel("test1", 3)
        task_model_2 = optas.TaskModel("test2", 4, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(
            T, tasks=[task_model_1, task_model_2], derivs_align=derivs_align
        )

        state = builder.get_model_states("test1")
        assert isinstance(state, optas.SX)
        assert state.shape[0] == 3
        assert state.shape[1] == T

        state = builder.get_model_states("test2", time_deriv=1)
        assert isinstance(state, optas.SX)
        assert state.shape[0] == 4
        assert state.shape[1] == T - 1

        T = 10
        derivs_align = True
        task_model_1 = optas.TaskModel("test1", 3)
        task_model_2 = optas.TaskModel("test2", 4, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(
            T, tasks=[task_model_1, task_model_2], derivs_align=derivs_align
        )

        state = builder.get_model_states("test1")
        assert isinstance(state, optas.SX)
        assert state.shape[0] == 3
        assert state.shape[1] == T

        state = builder.get_model_states("test2", time_deriv=1)
        assert isinstance(state, optas.SX)
        assert state.shape[0] == 4
        assert state.shape[1] == T

    def test_x(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)

        x = builder._x()
        assert isinstance(x, optas.SX)
        assert optas.vec(x).shape[0] == 30

    def test_p(self):
        cwd = pathlib.Path(
            __file__
        ).parent.resolve()  # path to current working directory
        urdf_filename = "tester_robot.urdf"
        urdf_path = os.path.join(cwd, urdf_filename)

        model = optas.RobotModel(urdf_filename=urdf_path)

        T = 10
        builder = optas.OptimizationBuilder(T, robots=model)
        builder.add_parameter("p", 1, T)

        p = builder._p()
        assert isinstance(p, optas.SX)
        assert optas.vec(p).shape[0] == 10

    def test_is_linear_in_x(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        x = builder._x()
        y = 2.0 * x
        assert builder._is_linear_in_x(y) == True

    def test_cost(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder.get_model_states("test")
        builder.add_cost_term("test_cost", optas.sumsqr(states))
        cost = builder._cost()
        assert isinstance(cost, optas.SX)
        assert cost.shape[0] == 1
        assert cost.shape[1] == 1

    def test_is_cost_quadratic(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder.get_model_states("test")
        builder.add_cost_term("test_cost", optas.sumsqr(states))

        assert builder.is_cost_quadratic() == True

        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder.get_model_states("test")
        builder.add_cost_term("test_cost", optas.cos(optas.sumsqr(states)))

        assert builder.is_cost_quadratic() == False

    # methods: add_decision_variables, add_parameters, and
    # add_cost_term already tested in methods above.

    def test_add_geq_inequality_constraint(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder._x()
        g_lin = states - 2.0
        builder.add_geq_inequality_constraint("test_con1", g_lin)
        g_nlin = optas.cos(states[0]) + 1.0
        builder.add_geq_inequality_constraint("test_con2", g_nlin)

        assert builder._lin_ineq_constraints.numel() == 30
        assert builder._ineq_constraints.numel() == 1

    def test_add_leq_inequality_constraint(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder._x()
        g_lin = states - 2.0
        builder.add_leq_inequality_constraint("test_con1", g_lin)
        g_nlin = optas.cos(states[0]) + 1.0
        builder.add_leq_inequality_constraint("test_con2", g_nlin)

        assert builder._lin_ineq_constraints.numel() == 30
        assert builder._ineq_constraints.numel() == 1

    def test_add_bound_inequality_constraint(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder._x()
        g_lin = states - 2.0
        builder.add_bound_inequality_constraint("test_con1", 1.0, g_lin, 10.0)
        g_nlin = optas.cos(states[0]) + 1.0
        builder.add_bound_inequality_constraint("test_con2", 1.0, g_nlin, 10.0)

        assert builder._lin_ineq_constraints.numel() == 2 * 30
        assert builder._ineq_constraints.numel() == 2 * 1

    def test_add_equality_constraint(self):
        T = 10
        task_model = optas.TaskModel("test", 3)
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        states = builder._x()
        g_lin = states - 2.0
        builder.add_equality_constraint("test_con1", g_lin)
        g_nlin = optas.cos(states[0]) + 1.0
        builder.add_equality_constraint("test_con2", g_nlin)

        assert builder._lin_eq_constraints.numel() == 30
        assert builder._eq_constraints.numel() == 1

    def test_integrate_model_states(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model)
        builder.integrate_model_states("test", 1, 1)
        assert builder._lin_eq_constraints.numel() == 2 * (T - 1)

        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        builder.integrate_model_states("test", 1, 1)
        assert builder._lin_eq_constraints.numel() == 2 * (T - 1)

    @pytest.mark.parametrize("derivs_align", [False, True])
    def test_model_T(self, derivs_align):
        # a model with its own T, e.g. controls with one column less than the states
        T = 10
        state = optas.TaskModel("state", 2, time_derivs=[0, 1])
        control = optas.TaskModel("control", 3, symbol="u", T=T - 1)
        builder = optas.OptimizationBuilder(
            T, tasks=[state, control], derivs_align=derivs_align
        )
        assert builder.get_model_states("state").shape == (2, T)
        assert builder.get_model_states("control").shape == (3, T - 1)

        quick = optas.TaskModel("quick", 2, time_derivs=[0, 1], T=4)
        builder = optas.OptimizationBuilder(T, tasks=quick, derivs_align=derivs_align)
        dT = 0 if derivs_align else 1
        assert builder.get_model_states("quick", time_deriv=1).shape == (2, 4 - dT)
        builder.integrate_model_states("quick", 1, 0.1)
        assert builder._lin_eq_constraints.numel() == 2 * 3

    def test_enforce_model_limits(self):
        cwd = pathlib.Path(
            __file__
        ).parent.resolve()  # path to current working directory
        urdf_filename = "tester_robot.urdf"
        urdf_path = os.path.join(cwd, urdf_filename)

        model = optas.RobotModel(urdf_filename=urdf_path)
        name = model.get_name()

        T = 10
        builder = optas.OptimizationBuilder(T, robots=model)
        builder.enforce_model_limits(name)
        assert builder._lin_ineq_constraints.numel() == 60

        # limits given as lists, one row per element with the given bounds
        builder = optas.OptimizationBuilder(T, robots=model)
        builder.enforce_model_limits(name, lo=[-0.5, -0.5, 0.0], up=[0.5, 0.5, 0.5])
        lo, _, up = builder._constraint_rows[f"__{name}_model_limit_0__"]
        assert lo.shape == (3, 1) and float(up[0]) == 0.5

    def test_initial_configuration(self):
        cwd = pathlib.Path(
            __file__
        ).parent.resolve()  # path to current working directory
        urdf_filename = "tester_robot.urdf"
        urdf_path = os.path.join(cwd, urdf_filename)

        model = optas.RobotModel(urdf_filename=urdf_path)
        name = model.get_name()

        T = 10
        builder = optas.OptimizationBuilder(T, robots=model)
        builder.initial_configuration(name)
        assert builder._lin_eq_constraints.numel() == 3

    def test_fix_configuration(self):
        cwd = pathlib.Path(
            __file__
        ).parent.resolve()  # path to current working directory
        urdf_filename = "tester_robot.urdf"
        urdf_path = os.path.join(cwd, urdf_filename)

        model = optas.RobotModel(urdf_filename=urdf_path)
        name = model.get_name()

        T = 10
        builder = optas.OptimizationBuilder(T, robots=model)
        builder.fix_configuration(name)
        assert builder._lin_eq_constraints.numel() == 3

    def test_fix_joints(self):
        urdf_path = os.path.join(pathlib.Path(__file__).parent, "tester_robot.urdf")
        model = optas.RobotModel(urdf_filename=urdf_path, time_derivs=[0, 1])
        name = model.get_name()

        T = 4
        builder = optas.OptimizationBuilder(T, robots=model)
        q_frozen = builder.add_parameter("q_frozen", 2)
        builder.fix_joints(name, ["joint2", "joint0"], q_frozen)
        builder.fix_joints(name, ["joint1"], 0.0, time_deriv=1)
        assert builder._lin_eq_constraints.numel() == 2 * T + (T - 1)

        # joint1 moves to its goal, the fixed joints stay at the parameter values
        Q = builder.get_model_states(name)
        builder.add_cost_term("goal", optas.sumsqr(Q - optas.DM([0.0, 0.5, 0.0])))
        dQ = builder.get_model_states(name, time_deriv=1)
        builder.add_cost_term("dq", optas.sumsqr(dQ - 1.0))  # dq = 1 unless fixed
        solver = optas.CasADiSolver(builder.build()).setup("qpoases")
        solver.reset_parameters({"q_frozen": [0.3, -0.2]})
        solution = solver.solve()
        assert solver.did_solve()
        Q = solution[f"{name}/q"].toarray()
        assert Q.shape == (3, T)
        assert optas.np.allclose(Q[0], -0.2) and optas.np.allclose(Q[2], 0.3)
        assert optas.np.allclose(Q[1], 0.5)
        dQ = solution[f"{name}/dq"].toarray()
        assert optas.np.allclose(dQ[1], 0.0) and optas.np.allclose(dQ[[0, 2]], 1.0)

    @pytest.mark.parametrize(
        "values", [1.0, [1.0, 2.0], optas.np.ones((2, 3)), optas.DM.ones(2, 3)]
    )
    def test_fix_joints_values(self, values):
        urdf_path = os.path.join(pathlib.Path(__file__).parent, "tester_robot.urdf")
        model = optas.RobotModel(urdf_filename=urdf_path)
        builder = optas.OptimizationBuilder(3, robots=model)
        builder.fix_joints(model.get_name(), ["joint0", "joint1"], values)
        assert builder._lin_eq_constraints.numel() == 6

    def test_fix_joints_errors(self):
        urdf_path = os.path.join(pathlib.Path(__file__).parent, "tester_robot.urdf")
        model = optas.RobotModel(urdf_filename=urdf_path)
        name = model.get_name()
        task = optas.TaskModel("task", 2)
        builder = optas.OptimizationBuilder(3, robots=model, tasks=task)
        with pytest.raises(ValueError, match="no actuated joints"):
            builder.fix_joints(name, ["joint0", "eff_joint", "nope"], 0.0)
        with pytest.raises(ValueError, match="must be a scalar"):
            builder.fix_joints(name, ["joint0", "joint1"], [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="not a robot model"):
            builder.fix_joints("task", ["joint0"], 0.0)
        builder.fix_joints(name, [], 0.0)  # nothing to fix
        assert builder._lin_eq_constraints.numel() == 0

    def test_build_QuadraticCostUnconstrained(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        X = builder.get_model_states("test")
        builder.add_cost_term("test_term", optas.sumsqr(X))
        opt = builder.build()
        assert opt.quadratic_cost == True
        assert opt.ncon == 0
        assert opt.ng + opt.nh == 0

    def test_build_QuadraticCostLinearConstraints(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        X = builder.get_model_states("test")
        builder.add_cost_term("test_term", optas.sumsqr(X))
        builder.add_bound_inequality_constraint("test_limits", -100, X, 100)
        opt = builder.build()
        assert opt.quadratic_cost == True
        assert opt.ncon == 20  # one row per bounded element
        assert opt.ng + opt.nh == 0

    def test_build_QuadraticCostNonlinearConstraints(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        X = builder.get_model_states("test")
        builder.add_cost_term("test_term", optas.sumsqr(X))
        builder.add_bound_inequality_constraint("test_limits", -100, X, 100)
        builder.add_equality_constraint("test_eq_constraints", X[0] * X[1])
        opt = builder.build()
        assert opt.quadratic_cost == True
        assert opt.ncon == 21
        assert opt.ng + opt.nh == 1

    def test_build_NonlinearCostUnconstrained(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        X = builder.get_model_states("test")
        builder.add_cost_term("test_term1", optas.sumsqr(X))
        builder.add_cost_term("test_term2", optas.cos(X[0] * X[1]))
        opt = builder.build()
        assert opt.quadratic_cost == False
        assert opt.ncon == 0
        assert opt.ng + opt.nh == 0

    def test_build_NonlinearCostLinearConstraints(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        X = builder.get_model_states("test")
        builder.add_cost_term("test_term1", optas.sumsqr(X))
        builder.add_cost_term("test_term2", optas.cos(X[0] * X[1]))
        builder.add_bound_inequality_constraint("test_limits", -100, X, 100)
        opt = builder.build()
        assert opt.quadratic_cost == False
        assert opt.ncon == 20  # one row per bounded element
        assert opt.ng + opt.nh == 0

    def test_build_NonlinearCostNonlinearConstraints(self):
        T = 10
        task_model = optas.TaskModel("test", 2, time_derivs=[0, 1])
        builder = optas.OptimizationBuilder(T, tasks=task_model, derivs_align=True)
        X = builder.get_model_states("test")
        builder.add_cost_term("test_term1", optas.sumsqr(X))
        builder.add_cost_term("test_term2", optas.cos(X[0] * X[1]))
        builder.add_bound_inequality_constraint("test_limits", -100, X, 100)
        builder.add_equality_constraint("test_eq_constraints", X[0] * X[1])
        opt = builder.build()
        assert opt.quadratic_cost == False
        assert opt.ncon == 21
        assert opt.ng + opt.nh == 1
