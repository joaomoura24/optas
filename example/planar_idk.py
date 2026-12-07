# Example of an Inverse Differential Kinematic (IK) solver
# written as an Quadratic Program (QP) applied to a 3 dof planar robot

# Python standard lib
import os
import pathlib

# OpTaS
import optas


def main():
    cwd = pathlib.Path(__file__).parent.resolve()  # path to current working directory

    urdf_filename = os.path.join(cwd, "robots", "planar_3dof.urdf")
    # Setup robot
    robot = optas.RobotModel(urdf_filename, time_derivs=[1])
    robot_name = robot.get_name()
    link_ee = "end"  # end-effector link name

    # Setup optimization builder
    builder = optas.OptimizationBuilder(T=1, robots=[robot], derivs_align=True)

    # get robot state variables
    dq = builder.get_model_states(robot_name, time_deriv=1)
    q = builder.add_parameter("q", robot.ndof)

    # Forward Differential Kinematics
    J = robot.get_global_link_linear_jacobian(link_ee, q)
    quat = robot.get_global_link_quaternion(link_ee, q)
    # End-effector orientation
    phi = 2.0 * optas.atan2(quat[2], quat[3])
    # Jacobian of the end-effector orientation
    J_phi = robot.get_global_link_angular_geometric_jacobian(link_ee, q)

    q_t = [2.39, -2.55, -0.46]
    dx = [0.01, 0.0]  # target end-effector displacement/velocity
    dt = 0.01
    lim = 0.1
    dq_min = [-lim, -lim, -lim]
    dq_max = [lim, lim, lim]

    # Setting optimization - cost term and constraints
    builder.add_cost_term("cost", optas.sumsqr(dq))

    builder.add_equality_constraint("FDK", J[0:2, :] @ dq, dx)

    builder.add_bound_inequality_constraint("joint", dq_min, dq, dq_max)

    #  bounds on orientation
    builder.add_bound_inequality_constraint(
        "task", -70 * (optas.pi / 180.0), phi + dt * J_phi[2, :] @ dq, 0.0
    )

    # setup solver
    optimization = builder.build()
    solver = optas.CasADiSolver(optimization).setup("qpoases")
    # set initial seed
    solver.reset_initial_seed({f"{robot_name}/dq": [0.0, 0.0, 0.0]})
    solver.reset_parameters({"q": q_t})
    # solve problem
    solution = solver.solve()
    print(solution[f"{robot_name}/dq"])

    # solution using the pseudo-inverse approach
    # it should give the same result as the QP for the case that the
    # solution is completely inside all the boundary constraints
    J_t = robot.get_global_link_linear_jacobian(link_ee, q_t)
    print(optas.pinv(J_t[0:2, :]) @ dx)

    return 0


if __name__ == "__main__":
    main()
