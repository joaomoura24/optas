# OpTaS Examples

Several examples are contained in this directory.
Run them from this directory, e.g. `$ python pushing.py`.

Many examples show their result in the OpTaS visualizer, which runs in the web browser ([viser](https://viser.studio)): open the address it prints, http://localhost:8080, and stop it with Ctrl+C.
The planning examples first compute the whole motion, then play it back, with a play/pause checkbox and a time slider.
Install everything the examples need with `$ pip install '.[example]'` from the repository root.

## Examples

### Position IK

The `example.py` script showcases some of the main features of OpTaS.

### Figure of Eight Planning

This script, `figure_eight_plan.py`, demonstrates how to implement a simple planner.
A hand-crafted task space trajectory is given, and the planner finds the joint space trajectory.

### Dual Arm

The script that runs the dual arm example is `dual_arm.py`.
The goal of this example is to demonstrate how multiple robots can be incorporated into a single optimization formulation.

A task space trajectory is hand crafted, for a dual arm setup using two KUKA robot arms.
A joint space plan is computed for both arms by solving an optimization problem in a single formulation.

### Pushing

`pushing.py` plans how a box is pushed to a goal pose (non-prehensile manipulation with complementarity constraints), then moves a KUKA arm along the contact point with an IK controller.

### Tracking

`TrackingBall.py` tracks a moving goal with the end-effector of a KUKA arm, with a velocity controller solved at every step, and plots the tracking error.

### Joint Space Planning

`simple_joint_space_planner.py` plans a joint space trajectory to a goal end-effector pose, keeping the arm above the floor.
`figure_eight_plan_6dof.py` is the figure of eight planner with the first joint fixed at its current position (`builder.fix_joints`).

### Collision Avoidance

`sphere_collision_avoidance.py` plans a trajectory for a KUKA arm that avoids spherical obstacles.

### Visualization

The `visualizer_example_*.py` scripts show the features of the visualizer: shapes, meshes and text (1, 2), a robot (3), a trajectory as a sequence of transparent robots (4), and animations (5, 6).
Scripts 3 to 6 take the robot as an argument, `lwr` (default) or `lbr`, e.g. `$ python visualizer_example_5.py lbr`.

### MPC

A basic task space MPC controller is demonstrated in the `point_mass_mpc.py` script.
The script implements a basic MPC controller, and plots the solution in a short animation.

The demonstration first computes a task space plan.
Then the robot (point mass) is tasked with tracking the plan whilst adapting to dynamic obstacles in the scene.
An obstacle, at execution time, is given some motion that impedes the plan - the goal of the MPC is to avoid the obstacle.
This is achieved via the MPC controller.

### Point Mass Planning

This example, in the script `point_mass_planner.py`, demonstrates how to plan a trajectory using a task model.

### Planar IK

The `planar_ik.py` script contains a simple example of a possible full Inverse Kinematics (IK) implementation for a planar three Degrees of Freedom (DoF) robot arm.
The task-space consists of the x and y position of the end-effector and the IK computes an optimal set of joint angles, using a non-linear program formulation solved with `CasADiSolver` (IPOPT).

### Planar IDK

The `planar_idk.py` script contains a simple example of a possible Inverse Differential Kinematics (IDK) implementation for a planar three DoF robot arm.
The task-space consists of a desired displacement of the x and y position of the end-effector and the IDK computes the optimal set of joint angle displacements as a Quadratic Program (QP) solved with `CasADiSolver` (qpOASES).
This formulation also adds bounds to the end-effector orientation and compares the result with the solution obtained through the pseudo-inverse approach.

