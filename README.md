<p align="center">
  <img src="https://raw.githubusercontent.com/joaomoura24/optas/master/doc/logo.png" width="60" align="right">
</p>

# OpTaS

> **Note:** This repository is based on the original [cmower/optas](https://github.com/cmower/optas), but has significantly diverged from it (see the [changelog](CHANGELOG.md)).

[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![CI](https://github.com/joaomoura24/optas/actions/workflows/ci.yaml/badge.svg)](https://github.com/joaomoura24/optas/actions/workflows/ci.yaml)
[![Docs](https://github.com/joaomoura24/optas/actions/workflows/documentation.yaml/badge.svg)](https://github.com/joaomoura24/optas/actions/workflows/documentation.yaml)


OpTaS (OPtimization-based TAsk Specification) is a light layer over [CasADi](https://web.casadi.org/) for robot optimization: it loads robots from URDF, gives their kinematics as CasADi expressions, and turns costs and constraints on them into CasADi problems for inverse kinematics, trajectory optimization and model predictive control.

- Code: [https://github.com/joaomoura24/optas](https://github.com/joaomoura24/optas)
- Documentation: [https://joaomoura24.github.io/optas/](https://joaomoura24.github.io/optas/)
- Issues: [https://github.com/joaomoura24/optas/issues](https://github.com/joaomoura24/optas/issues)
- ICRA 2023 paper:
  - (arXiv) [https://arxiv.org/abs/2301.13512](https://arxiv.org/abs/2301.13512)
  - (ieee) [https://ieeexplore.ieee.org/document/10161272](https://ieeexplore.ieee.org/document/10161272)
- Video: [https://youtu.be/gCMNOenFngU](https://youtu.be/gCMNOenFngU)
- Presentation: [https://vimeo.com/824802366](https://vimeo.com/824802366)

In the past, OpTaS supported ROS from an internal module. This functionality, with additional updates, has now been moved to a dedicated repository: [optas_ros](https://github.com/cmower/optas_ros).

# Example

<p align="center">
  <img src="https://raw.githubusercontent.com/joaomoura24/optas/master/doc/image/kuka_example.png" width="61.803398875%">
</p>


In this example we implement an optimization-based IK problem.
The problem computes an optimal joint configuration $q^*\in\mathbb{R}^n$ given by

$$
q^* = \underset{q}{\text{arg}\min}~\|\|q - q_N\|\|^2\quad\text{subject to}\quad p(q) = p_g, q^-\leq q \leq q^+
$$

where
* $q\in\mathbb{R}^n$ is the joint configuration for an $n$-dof robot (in our example, we use the KUKA LWR in the above figure with $n=7$),
* $q_N\in\mathbb{R}^n$ is a nominal joint configuration,
* $\|\|\cdot\|\|$ is the Euclidean norm,
* $p: \mathbb{R}^n\rightarrow\mathbb{R}^3$ computes the end-effector position via the forward kinematics,
* $p_g\in\mathbb{R}^3$ is a goal position, and
* $q^-, q^+\in\mathbb{R}^n$ is the lower and upper joint position limits respectively.

The example problem has a quadratic cost function with nonlinear constraints.
We use the nominal configuration $q_N$ as the initial seed for the problem.

The following example script showcases some of the main features of OpTaS:
creating a robot model,
building an optimization problem,
passing the problem to a solver,
computing an optimal solution, and
visualizing the robot in a given configuration.

```python
import os
import pathlib

import optas

# Specify URDF filename
cwd = pathlib.Path(__file__).parent.resolve()  # path to current working directory
urdf_filename = os.path.join(
    cwd, "robots", "kuka_lwr", "kuka_lwr.urdf"
)  # KUKA LWR, 7-DoF

# Setup robot model
robot = optas.RobotModel(urdf_filename=urdf_filename)
name = robot.get_name()

# Setup optimization builder
T = 1
builder = optas.OptimizationBuilder(T, robots=robot)

# Setup parameters
qn = builder.add_parameter("q_nominal", robot.ndof)
pg = builder.add_parameter("p_goal", 3)

# Constraint: end goal
q = builder.get_model_state(name, 0)
end_effector_name = "end_effector_ball"
p = robot.get_global_link_position(end_effector_name, q)
builder.add_equality_constraint("end_goal", p, pg)

# Cost: nominal configuration
builder.add_cost_term("nominal", optas.sumsqr(q - qn))

# Constraint: joint position limits
builder.enforce_model_limits(name)  # joint limits extracted from URDF

# Build optimization problem
optimization = builder.build()

# Interface optimization problem with a solver
solver = optas.CasADiSolver(optimization).setup("ipopt")

# Specify a nominal configuration
q_nominal = optas.deg2rad([0, 45, 0, -90, 0, -45, 0])

# Get end-effector position in nominal configuration
p_nominal = robot.get_global_link_position(end_effector_name, q_nominal)

# Specify a goal end-effector position
p_goal = p_nominal + optas.DM([0.0, 0.3, -0.2])

# Reset solver parameters
solver.reset_parameters({"q_nominal": q_nominal, "p_goal": p_goal})

# Reset initial seed
solver.reset_initial_seed({f"{name}/q": q_nominal})

# Compute a solution
solution = solver.solve()
q_solution = solution[f"{name}/q"]

# Visualize the robot
vis = optas.Visualizer()

# Draw goal position and start visualizer
vis.sphere(0.05, rgb=[0, 1, 0], position=p_goal.toarray().flatten().tolist())
# vis.robot(robot, q=q_nominal,display_link_names=True,show_links=True)   # nominal
vis.robot(robot, q=q_solution, display_link_names=True, show_links=True)  # solution

vis.start()
```

`vis.start()` prints the address of the visualizer, http://localhost:8080, to open in a web browser, and serves it until Ctrl+C.
On a remote machine, open `http://<remote-host>:8080` or forward the port with `ssh -L 8080:localhost:8080 <remote-host>`.

Run the example script [example.py](example/example.py).
Other examples, including dual-arm planning, Model Predictive Control, Trajectory Optimization, etc can be found in the [example/](example) directory.

## Robot models

`RobotModel` loads a URDF (or xacro) with revolute, continuous, prismatic, fixed and planar joints.
A `planar` joint, e.g. a mobile base, becomes three joints `{name}_x`, `{name}_y` (along two directions in the plane normal to its axis) and `{name}_theta` (rotation about its axis), so `q` holds (x, y, theta) in its place.

This version of OpTaS does not support `floating` joints.

Jacobians: `get_global_link_jacobian(link, q, kind="geometric")`, or `get_link_jacobian(link, q, base_link, kind=...)` relative to a base link, where `kind` is `geometric` ([linear; angular velocity], 6 rows), `analytical` ([linear; roll-pitch-yaw rates], 6 rows), `linear`, `angular_geometric`, `angular_analytical` or `log` (3 rows each). The same `kind` selects the Jacobian of `_jacobian_dot` (dJ/dt), `_jacobian_dot_times_dq` (dJ/dt dq, for acceleration tasks J ddq + dJ/dt dq) and `_jacobian_hessian` (dJ/dq). Each has a `_function` version.

For orientation tasks:
- To track a target orientation, use the log map: `get_global_link_log(link, q, R_target)` is the orientation error (a rotation vector, zero at the target, its norm the angle to it) and `get_global_link_log_jacobian` its Jacobian (`get_link_log*` relative to a base link). Unlike roll-pitch-yaw (`get_*_rpy` and the analytical Jacobians), it is not singular at a pitch of ±90°.
- To keep a tool axis within an angle `alpha` of a direction `d`, with the rotation about that axis free, constrain the axis: `d.T @ get_global_link_axis(link, q, "z") >= cos(alpha)`.

## Solvers

`CasADiSolver(optimization).setup(solver_name, solver_options)` takes any QP (conic) or NLP solver plugin that CasADi has, with the plugin's options ([CasADi docs](https://web.casadi.org/docs/)):

| Problem | Plugins (in the CasADi wheel) |
|---|---|
| Quadratic cost, linear constraints (QP) | `qpoases`, `qrqp`, `daqp`, `highs`, `proxqp`, `osqp` |
| Nonlinear (NLP) | `ipopt`, `sqpmethod` (its QP solver is set with `{"qpsol": ...}`) |
| Mixed-integer | `bonmin` |

Each inequality on a single decision variable (e.g. `lo <= q <= up`, or `q + dq` with `q` a parameter) is passed to the solver as a bound on that variable (`lbx`, `ubx`), which solvers handle faster than a general constraint; the other constraints are rows (`lbg <= g <= ubg`). `setup(..., variable_bounds=False)` keeps every constraint as a row. Which is faster depends on the solver and problem, so time both when it matters: bounds help DAQP and generated code (KUKA differential-IK step 6.0 -> 2.3 us) and an ipopt trajectory (35 -> 25 ms), while rows were faster for qpOASES on the same step (142 vs 164 us) and for IK with ipopt (5.8 vs 6.6 ms).

A QP can also be given to an NLP solver. Some plugins need options:

- `daqp` fails when the Hessian is only positive semidefinite (e.g. slack variables with no cost) unless `{"daqp": {"eps_prox": 1e-6}}`.
- `proxqp`'s default tolerance (`eps_abs` 1e-3) gives errors around 1e-2; use e.g. `{"proxqp": {"eps_abs": 1e-9}}`.
- `osqp` does not load with CasADi 3.8.2 (its wheel reports "OSQP interface requires OSQP version >= 1.0.0"); it works with CasADi 3.7.

`solver.violated_constraints(solution)` lists the constraints a solution violates, which helps to see why a solve failed.

## Code generation

A problem solved with `CasADiSolver` can be turned into C and compiled (needs `gcc`), e.g. to call it from a C++ controller:

```python
# The example has nonlinear constraints: SQP with qrqp for the QP steps (for a QP: daqp, qrqp or highs)
solver = optas.CasADiSolver(optimization).setup("sqpmethod", {"qpsol": "qrqp"})
solver.reset_parameters({"q_nominal": q_nominal})  # parameters that are not inputs keep these values
solver.reset_initial_seed({f"{name}/q": q_nominal})
F = solver.to_function("ik", inputs=["p_goal"], outputs=[f"{name}/q"])
library = solver.generate(F, "build")  # build/ik.c, build/ik.h, build/libik.so
```

`to_function` returns a CasADi function that can also be called from Python. Load the library with `casadi.external("ik", library)`, or with `dlopen` through the CasADi C API in `ik.h`. CasADi can generate code for some solvers only (e.g. qrqp, daqp, highs; not qpoases, proxqp or ipopt). `sqpmethod` works well near the seed but can fail on IK with goals far from it, where `ipopt` is more robust.

# Support

Tested on Ubuntu 24.04 with Python 3.12 (see the [CI workflow](.github/workflows/ci.yaml)).

# Install

Ubuntu's system Python does not allow `pip install` outside a virtual environment ([PEP 668](https://peps.python.org/pep-0668/)), so install OpTaS in one:

```
$ sudo apt install python3-venv
$ python3 -m venv ~/.venvs/optas
$ source ~/.venvs/optas/bin/activate
(optas) $ python -m pip install --upgrade pip
```

Run the commands below, and any script that uses OpTaS, with the environment activated.

## Via pip

```
$ pip install 'pyoptas @ git+https://github.com/joaomoura24/optas.git'
```

Note that `pip install pyoptas` installs the original upstream package from PyPI, not this version.

The core install only needs CasADi, NumPy, SciPy and urdf-parser-py.
Optional features are available as extras, e.g. `'pyoptas[vis,xacro] @ git+...'`:

| Extra | Adds | Needed for |
|---|---|---|
| `vis` | viser, trimesh | `optas.Visualizer` (in the web browser) |
| `xacro` | xacro | loading models from xacro files |
| `all` | all of the above | |

## From source

1. `$ git clone --recursive https://github.com/joaomoura24/optas.git` (the `--recursive` flag is only needed to build the documentation)
2. `$ cd optas`
3. `$ pip install .` (or `$ pip install '.[all]'` for all optional features)
   - to run the examples: `$ pip install '.[example]'`
   - to run the tests: `$ pip install '.[test]'`

Add `-e` (e.g. `$ pip install -e '.[test]'`) to work on the code without reinstalling after each change.

### Build documentation

1. `$ cd /path/to/optas/doc`
2. `$ sudo apt install doxygen graphviz`
3. `$ python gen_mainpage.py`
4. `$ doxygen`
5. Open the documentation in either HTML or PDF:
   - `html/index.html`
   - `latex/refman.pdf`

### Run tests

1. `$ cd /path/to/optas`
2. `$ pytest tests` runs all tests; a single file can be run with e.g. `$ pytest tests/test_solver.py`

The code generation tests are skipped unless `gcc` is installed.

# Known Issues

- Loading robot models from xacro files is supported, however there can be issues if you are running this in a ROS agnositic environment. If you do not have ROS installed, then the xacro file should not contain ROS-specific features. For further details see [here](https://github.com/cmower/optas/issues/78).

# Citation

If you use OpTaS in your work, please consider including the following citation.

```bibtex
@inproceedings{mower23,
  author={Mower, Christopher E. and Moura, Jo\~{a}o and Behabadi, Nazanin Zamani and Vijayakumar, Sethu and Vercauteren, Tom and Bergeles, Christos},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  title={OpTaS: An Optimization-based Task Specification Library for Trajectory Optimization and Model Predictive Control},
  year={2023},
  doi={10.1109/ICRA48891.2023.10161272}
}
```

The preprint can be found on [arXiv](https://arxiv.org/abs/2301.13512).

# Contributing

We welcome contributions from the community.
If you come across any issues or inacuracies in the documentation, please [submit an issue](https://github.com/joaomoura24/optas/issues/new/choose).
If you would like to contribute any new features, please [fork the repository](https://github.com/joaomoura24/optas/fork), and submit a pull request.

# Acknowledgement

This research received funding from the European Union’s Horizon 2020 research and innovation program under grant agreement No. 101016985 ([FAROS](https://h2020faros.eu/)).
Further, this work was supported by core funding from the Wellcome/EPSRC [WT203148/Z/16/Z; NS/A000049/1].
T. Vercauteren is supported by a Medtronic / RAEng Research Chair [RCSRF1819\7\34], and C. Bergeles by an ERC Starting Grant [714562].
This work has received funding from the European Union’s Horizon 2020 research and innovation programme under grant agreement No 101017008, Enhancing Healthcare with Assistive Robotic Mobile Manipulation ([HARMONY](https://harmony-eu.org/)).

<p align="center">
  <img src="https://raw.githubusercontent.com/joaomoura24/optas/master/doc/image/eu.png" width="180" align="left">
</p>
