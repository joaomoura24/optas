# Changelog

Changes in this version of OpTaS compared with the original [cmower/optas](https://github.com/cmower/optas).

## Unreleased

### CasADi is the only solver back end

- `CasADiSolver` is the only solver. `ScipyMinimizeSolver`, `OSQPSolver` and `CVXOPTSolver` are removed, along with the `solvers` extra. Use a CasADi plugin instead (see the README Solvers section), e.g. `setup("ipopt")` instead of scipy's SLSQP, and `setup("qpoases")` or `setup("daqp")` instead of OSQP/CVXOPT.
- The abstract `Solver` base class is merged into `CasADiSolver`; `opt_type` is removed.
- The seven `Optimization` subclasses (`QuadraticCostUnconstrained`, ..., `MixedIntegerNonlinearCostNonlinearConstrained`) are replaced by one `Optimization` class. Use `opt.quadratic_cost`, `opt.ncon` and `opt.has_discrete_variables()` instead of the class type. On a problem without constraints, `k`, `a`, `g` and `h` are now functions with an empty output (they were `None`).
- `Optimization` no longer has the stacked `v(x, p) >= 0` form (`specify_v`, `v`, `dv`, `ddv`, `lbv`, `ubv`, `nv`), the constraint derivatives `dg`, `ddg`, `dh`, `ddh`, the constant bounds `lbk`/`ubk`/`lba`/`uba`/`lbg`/`ubg`/`lbh`/`ubh`, or the helpers `vertcon` and `derive_jacobian_and_hessian_functions`; only the removed solvers used them. All constraints are given as rows `lbcon(p) <= con(x, p) <= ubcon(p)`. `df`, `ddf`, `P`, `q`, `M`, `c`, `A` and `b` are derived on first use; `P` and `q` are `None` when the cost is not quadratic.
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

### Fixes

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

### Examples

- The ICRA 2023 paper experiments (`example/experiment1.py`, `experiment2.py`) and their EXOTica files are removed.
- The examples use CasADi solvers only. `pushing.py` had the pusher angle bounds swapped and the wrong sign on the normal force; both are fixed.
- `torque_control_example.py` and `pybullet_api.py` are removed: the torque control example needed a physics simulator, and OpTaS focuses on robot motion. `simple_joint_space_planner.py` takes the robot from a xacro file, and `TrackingBall.py` (which was the script twice) shows its plot after the visualizer stops.
- `simple_joint_space_planner.py`, `dual_arm.py` and `figure_eight_plan.py` are plain classes instead of `Manager` subclasses.
- `pushing.py`: the controls have `T - 1` columns, as their model says.
- `figure_eight_plan_6dof.py` uses `fix_joints`, and the examples use the new variable names (the old seeds, e.g. `{name}/q/x` in `figure_eight_plan.py`, `planar_ik.py`, `planar_idk.py` and `pushing.py`, no longer matched).
- The nextage and r2d2 meshes are STL instead of COLLADA (DAE), so pycollada is not needed; their colours are URDF materials.
