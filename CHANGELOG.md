# Changelog

Changes in this version of OpTaS compared with the original [cmower/optas](https://github.com/cmower/optas).

## 2.0.0 (2026-12-05)

### Packaging and CI

- All metadata is in `pyproject.toml` (`setup.py` is removed, setuptools is no longer pinned). Python 3.12 or later, with tested minimum versions of numpy, scipy and casadi.
- The required dependencies are numpy, scipy, casadi and urdf-parser-py. The visualizer (`vis` extra) and xacro (`xacro` extra) are optional and imported only when used; `all`, `example` and `test` extras group them.
- One CI workflow runs black and the tests on Ubuntu 24.04; the docs deploy with the official GitHub Pages actions; Dependabot replaces the monthly submodule-update workflow. The code is formatted with black 26.
- The README links, badges and install instructions (in a virtual environment) point to this repository.

### Faster solves and code generation

- `reset_parameters` and `reset_initial_seed` write into preallocated numpy buffers, statistics are fetched only when asked for, and the CasADi functions remove repeated subexpressions (`cse`). A KUKA differential-IK QP step (qpOASES) takes 135 us instead of 350 us.
- Each equality and each bound constraint `lo <= expr <= up` is one constraint row (it was one row per side), with bounds that may depend on parameters; the bounds are re-evaluated only when those parameters change.
- The geometric Jacobian (and the Jacobians built on it) walks the chain of joints once, sharing it with the forward kinematics, instead of recomputing the kinematics for every joint: building a KUKA end-effector Jacobian takes 7 ms instead of 46 ms, with 293 instead of 810 operations.
- Inequality constraints on a single decision variable (`lo <= a * x_j + c(p) <= up`, e.g. joint position and velocity limits) are passed to the solver as variable bounds `lbx <= x <= ubx` instead of constraint rows; several on the same variable are intersected. A generated KUKA teleoperation QP (DAQP) takes 2.3 us instead of 3.2 us per step, and a KUKA trajectory with ipopt solves in 25 ms instead of 35 ms. `stats()["solution"]["lam_g"]` has one entry per remaining row; the multipliers of the bounds are in `lam_x`. `setup(..., variable_bounds=False)` keeps every constraint as a row, which can be faster for qpOASES and small ipopt problems: a KUKA differential-IK step with qpOASES takes 142 us instead of 164 us, and IK with ipopt (50 random goals) 5.8 ms instead of 6.6 ms (38.2 instead of 40.8 iterations).
- The analytical (roll-pitch-yaw) Jacobians are `rpy_rate_matrix(rpy)` times the angular rows of the geometric Jacobian, with the angles from `r2rpy` (new in `spatialmath`, the inverse of `rpy2r`), instead of differentiating the roll-pitch-yaw angles. For the KUKA end effector, the 6-row Jacobian has 397 instead of 1042 operations, evaluates in 1.4 us instead of 3.3 us and builds in 7 ms instead of 19 ms (relative to a base link: 530 instead of 1462 operations, 1.7 instead of 4.4 us).
- Any CasADi QP or NLP solver plugin can be used by name (e.g. `daqp`, `proxqp`, `highs`, `qrqp`), not only a fixed list.
- `CasADiSolver.to_function(name, inputs, outputs)` returns a CasADi function from parameters to decision variables, and `generate(function, directory)` writes it as C and compiles a shared library for solvers that CasADi can generate code for (e.g. a KUKA QP with DAQP runs in 2.3 us).

### CasADi is the only solver back end

- `CasADiSolver` is the only solver. `ScipyMinimizeSolver`, `OSQPSolver` and `CVXOPTSolver` are removed, along with the `solvers` extra. Use a CasADi plugin instead (see the README Solvers section), e.g. `setup("ipopt")` instead of scipy's SLSQP, and `setup("qpoases")` or `setup("daqp")` instead of OSQP/CVXOPT.
- The abstract `Solver` base class is merged into `CasADiSolver`; `opt_type` is removed.
- The seven `Optimization` subclasses (`QuadraticCostUnconstrained`, ..., `MixedIntegerNonlinearCostNonlinearConstrained`) are replaced by one `Optimization` class. Use `opt.quadratic_cost`, `opt.ncon` and `opt.has_discrete_variables()` instead of the class type.
- `Optimization` holds only what CasADi solvers take: the cost `f(x, p)` and the constraints as rows `lbcon(p) <= con(x, p) <= ubcon(p)` (`con`, `lbcon`, `ubcon`, `ncon`, `constraint_rows`); CasADi differentiates them itself. Removed, as only the removed solvers used them: the stacked `v(x, p) >= 0` form (`specify_v`, `v`, `dv`, `ddv`, `lbv`, `ubv`, `nv`); the four constraint groups `k`, `a`, `g`, `h` (linear/nonlinear inequalities and equalities, with `nk`, `na`, `ng`, `nh` and their containers `lin_ineq_constraints`, `lin_eq_constraints`, `ineq_constraints`, `eq_constraints`) and their derivatives and bounds; the QP matrices `P`, `q`, `M`, `c`, `A`, `b`; the cost derivatives `df`, `ddf`; and the helpers `derive_jacobian_function`, `derive_hessian_function`, `vertcon`, `specify_bounded_constraints`. The models are passed to the constructor (`set_models` is removed).
- `OptimizationBuilder` no longer sorts constraints into linear and nonlinear (each check re-vectorized every variable, which slowed down building large problems); `is_cost_quadratic` is removed (use `quadratic_cost` of the built problem). A bound constraint `lo <= expr <= up` whose bounds depend on the decision variables is two rows, `{name}_l` and `{name}_r`.
- `SXContainer.dict2vec(d, out=None)` returns a numpy array instead of a DM, writes into `out` when given, and raises a `ValueError` on unknown labels (they were ignored) and on values of the wrong size; `vec2dict` checks the size of the vector. The solver uses them for seeds, parameters and solutions. `SXContainer.zero()` and adding two containers (`+`) are removed.
- `violated_constraints(x, p=None, tol=1e-6)` returns a list of the violated constraints only (`ViolatedConstraint` with `label`, `lower`, `value`, `upper` and `violation`), instead of four lists of every constraint; the old version also marked equalities as violated whenever they were negative.
- `evaluate_cost_terms` returns `{label: value}` and `evaluate_cost` a float; in both, `p` defaults to the parameters set by `reset_parameters`.

### Visualizer in the web browser, no PyBullet

- `optas.Visualizer` draws with [viser](https://viser.studio) in the web browser instead of a VTK window; the `vis` extra installs `viser` and `trimesh` instead of `vtk`. `start()` prints the address (http://localhost:8080) and serves until Ctrl+C, or for `quit_after_delay` seconds. `Visualizer` takes `host` and `port`; `window_size` and `background_color` are removed.
- The drawing methods return viser handles instead of VTK actors, so they can be moved or removed later (`handle.position = ...`, `handle.remove()`).
- `stl` and `obj` are replaced by `mesh`, which loads any format trimesh reads (with an optional texture). `cylinder_urdf` is replaced by `cylinder`, whose axis is now along z as in URDF. `save` is removed.
- The VTK styling options are removed: `alpha` and `linewidth` of `line` (now `width`); `scale`, `rgb` and `alpha` of `text`; the line widths, sphere resolutions, link centre colours, link name sizes and colours, and grid transparency and inner lines of `link`, `grid_floor`, `robot` and `robot_traj`.
- Animations (`robot_traj` and `sphere_traj` with `animate=True`) loop, with a play/pause checkbox and a time slider; the moving robot or sphere takes the first transparency of `alpha_spec`. `add_animation(update, duration)` adds your own, and `show_time(t)` shows every animation at time t.
- Fixed: the visual origin of each URDF link was applied twice.
- PyBullet is removed (it is no longer in the `example` extra). The examples that played their plans in PyBullet play them in the visualizer instead.

### Fixed joints instead of parameter joints

- `RobotModel(param_joints=...)` is replaced by `OptimizationBuilder.fix_joints(name, joints, values, time_deriv=0)`, which keeps the given joints at `values` (a number, one value per joint, or one column per time step; it can be a parameter) at every time step. All joints are decision variables, so `get_model_states` returns every joint and the joint limits apply to the fixed joints too.
- The decision variables are named `{name}/q`, `{name}/dq`, ... (and `{name}/y` for a `TaskModel`) instead of `{name}/q/x`; the `{name}/q/p` parameters are removed. Seeds, `to_function` outputs and solutions use the new names.
- Removed: `get_model_parameters`, `get_model_parameter`, `get_robot_states_and_parameters`, `state_optimized_name`, `state_parameter_name`, `extract_optimized_dimensions`, `extract_parameter_dimensions`, `num_opt_joints`, `num_param_joints`, the `optimized_joint_*` and `parameter_joint_*` names and indexes, and the `*_optimized_joint_limits`.
- To migrate: build the robot without `param_joints`, use `get_model_states` instead of `get_robot_states_and_parameters`, pass full-size values (no `extract_*_dimensions`), and fix the other joints, e.g. `q_fixed = builder.add_parameter("q_fixed", len(joints))`, `builder.fix_joints(name, joints, q_fixed)`, then `reset_parameters({"q_fixed": ...})`; for velocities, `builder.fix_joints(name, joints, 0.0, time_deriv=1)`.

### Planar joints

- URDF `planar` joints are supported: each one becomes, at load time, the joints `{name}_x` and `{name}_y` (prismatic, in the plane normal to its axis) and `{name}_theta` (continuous, about its axis), so `q` holds (x, y, theta) and the kinematics and Jacobians work as for any other joint. `floating` joints are not supported.
- Joints whose `<limit>` has no `lower`/`upper` (e.g. only `velocity`) are treated as unlimited instead of failing.

### Log-map orientation error

- `log3(R)` (rotation vector of a rotation matrix) and `jlog3(e)` (Jacobian of the log map) in `spatialmath`, smooth at zero rotation.
- `get_global_link_log(link, q, R_target=None)` and `get_global_link_log_jacobian` give the link orientation as a rotation vector (with `R_target`, the orientation error from the target) and its Jacobian `jlog3(e) @ R.T @ J_w`; `get_link_log` and `get_link_log_jacobian` do the same relative to a base link, and all four have `_function` versions (without a target). For orientation tracking they replace roll-pitch-yaw, which is singular at a pitch of ±90°.

### Jacobian time derivatives and dJ/dq

- `get_global_link_jacobian(link, q, kind="geometric", R_target=None)` and `get_link_jacobian(link, q, base_link, kind=...)`, with `_function` versions, give the Jacobian of any kind (the per-kind methods, e.g. `get_global_link_analytical_jacobian`, remain).
- `get_global_link_jacobian_dot(link, q, dq, kind="geometric", R_target=None)` gives dJ/dt, `get_global_link_jacobian_dot_times_dq` the product dJ/dt dq (the task acceleration at zero joint acceleration, as in J ddq + dJ/dt dq) without forming dJ/dt, and `get_global_link_jacobian_hessian(link, q, kind=...)` gives dJ/dq as the blocks [dJ/dq_0, ..., dJ/dq_(n-1)]. `kind` is any Jacobian of the model: `geometric`, `analytical`, `linear`, `angular_geometric`, `angular_analytical` or `log` (with `R_target`). `get_link_jacobian_dot`, `get_link_jacobian_dot_times_dq` and `get_link_jacobian_hessian` do the same relative to a base link, and all six have `_function` versions, of `(q, dq)` for the first two.
- They are computed in closed form from the chain of joints (cross products of the Jacobian columns) instead of by differentiating the Jacobian. For the KUKA end effector, dJ/dt dq takes 1.2 to 4.8 us instead of 1.4 to 15.4 us, and dJ/dq 1.7 to 8.5 us instead of 1.8 to 42 us (the largest gains for the analytical Jacobian).
- `rpy_rate_matrix(rpy)` (angular velocity to roll-pitch-yaw rates) and `vec_jacobian(fun, x)` in `spatialmath`; `listify_output(n_states=2)` splits a trajectory of `dq` as well as `q`.

### Fixes

- `get_link_transform` (and the functions built on it) gave `T_link @ inv(T_base)` instead of `inv(T_base) @ T_link`, so link poses relative to a base link were wrong.
- The Jacobians relative to a base link (`get_link_geometric_jacobian`, `get_link_linear_jacobian`, `get_link_angular_geometric_jacobian`, `get_link_analytical_jacobian`) give the motion of the link relative to the base link, also when the base moves with `q` (e.g. an arm on a mobile base, or one hand relative to the other). They gave the link's motion in the world rotated into the base frame, so the linear rows were not `d(p_rel)/dq` and did not match the relative rpy rows of the analytical Jacobian. Nothing changes when the base does not move with `q`. The analytical Jacobian docstrings state that they use roll-pitch-yaw angles, singular at a pitch of ±90°.
- `Quaternion.getrotm` had wrong elements in its rotation matrix.
- Solver options given to one `setup` call no longer leak into later solvers (mutable default argument).
- The tests that failed in the original pass: state leaking between solver tests, an infeasible final-state constraint in the mixed-integer example, and the roboticstoolbox >= 1.5 API. The kinematics tests check relative poses, Jacobians (against finite differences), link axes and a non-planar robot (KUKA LWR).
- `reset_initial_seed` and `reset_parameters` raise a `ValueError` on unknown labels (they were ignored, so a misspelt seed silently started from zero).
- A model's own `T` (`TaskModel(..., T=n)`, `RobotModel(..., T=n)`) sets its number of time steps; the builder ignored it and used its own `T`. `integrate_model_states` follows the model's `T`.
- `Quaternion.getrpy` gives a pitch of -pi/2 (it gave +pi/2) at gimbal lock with a negative pitch.
- `RobotModel` closes the URDF file after reading it (no ResourceWarning).
- `time_derivs`, `dlim`, `robots` and `tasks` default to `None` instead of a list or dictionary shared between calls.
- The 20 deprecated Jacobian aliases without `link` in their name (e.g. `get_geometric_jacobian`, `get_global_analytical_jacobian_function`) are removed; use the names with `link` (e.g. `get_link_geometric_jacobian`, `get_global_link_analytical_jacobian_function`).

- `get_random_joint_positions` with `xlim`/`ylim`/`zlim` works (it crashed with a `base_link` and ignored the limits without one; the root link is now the default base). Joints without position limits (e.g. continuous) are sampled in [-pi, pi] instead of [-1e9, 1e9].
- `get_global_link_geometric_jacobian_function` honours `numpy_output`; `RobotModel` accepts `qddlim` as a numpy array; a wrong input shape to a batched (`n > 1`) function gives its error message instead of an `AttributeError`.
- `enforce_model_limits` no longer takes `safe_frac`: pass `lo` and `up`, or change the limits in the URDF.

- `optas.templates` (`Manager`, `ROSManager`, `ROSController`, `ROSPlanner`) is removed: the ROS classes did not work (undefined names in `ROSPlanner.plan` and the ROS 1 publisher), and `Manager` only wrapped `solver.solve()`. PyYAML is no longer a dependency.
- `OptimizationBuilder.initial_configuration` is removed; use `fix_configuration`, which is the same at `t=0` (its default).

### Removed

- `RobotModel.rnea` (inverse dynamics) is removed: nothing in OpTaS used it. OpTaS focuses on kinematic motion planning; inverse dynamics can come back with a use case (e.g. torque limits).

### Examples

- The ICRA 2023 paper experiments (`example/experiment1.py`, `experiment2.py`) and their EXOTica files are removed.
- The examples use CasADi solvers only. `pushing.py` had the pusher angle bounds swapped and the wrong sign on the normal force; both are fixed.
- `torque_control_example.py` and `pybullet_api.py` are removed: the torque control example needed a physics simulator, and OpTaS focuses on robot motion. `simple_joint_space_planner.py` takes the robot from a xacro file, and `TrackingBall.py` (which was the script twice) shows its plot after the visualizer stops.
- `simple_joint_space_planner.py`, `dual_arm.py` and `figure_eight_plan.py` are plain classes instead of `Manager` subclasses.
- `pushing.py`: the controls have `T - 1` columns, as their model says.
- `figure_eight_plan_6dof.py` uses `fix_joints`, and the examples use the new variable names (the old seeds, e.g. `{name}/q/x` in `figure_eight_plan.py`, `planar_ik.py`, `planar_idk.py` and `pushing.py`, no longer matched).
- The nextage and r2d2 meshes are STL instead of COLLADA (DAE), so pycollada is not needed; their colours are URDF materials.
