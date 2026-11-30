import os
import pathlib
import optas
import numpy as np
from optas.templates import Manager

cwd = pathlib.Path(__file__).parent.resolve()  # path to current working directory


class SimpleJointSpacePlanner(Manager):
    def __init__(self, xacro_filename, ee_link, duration):
        self.duration = duration
        self.ee_link = ee_link
        self.xacro_filename = xacro_filename
        super().__init__()

    def setup_solver(self):
        T = 20  # number of time steps
        dt = self.duration / float(T - 1)

        self.robot = optas.RobotModel(
            xacro_filename=self.xacro_filename, time_derivs=[0, 1]
        )
        self.name = self.robot.get_name()
        builder = optas.OptimizationBuilder(T=T, robots=self.robot, derivs_align=True)

        qn = builder.add_parameter("nominal_joint_state", self.robot.ndof)
        qc = builder.add_parameter("current_joint_state", self.robot.ndof)
        pg = builder.add_parameter("position_goal", 3)
        og = builder.add_parameter("orientation_goal", 4)

        # Constraint: initial configuration
        builder.fix_configuration(self.name, config=qc)

        # Constraint: final pose
        qF = builder.get_model_state(self.name, -1)
        pF = self.robot.get_global_link_position(self.ee_link, qF)
        oF = self.robot.get_global_link_quaternion(self.ee_link, qF)
        builder.add_equality_constraint("final_position", pF, pg)
        builder.add_equality_constraint("final_orientation", oF, og)

        # Constraint: dynamics
        builder.integrate_model_states(self.name, time_deriv=1, dt=dt)

        # Constraint: keep end-effector above zero
        zpad = 0.05  # cm
        for t in range(T):
            q = builder.get_model_state(self.name, t)

            # Cost: nominal pose
            builder.add_cost_term(f"nominal_{t}", 0.1 * optas.sumsqr(q - qn))

            p = self.robot.get_global_link_position(self.ee_link, q)
            z = p[2]
            zsafe = z + zpad
            builder.add_geq_inequality_constraint(f"eff_safe_{t}", zsafe)

            p = self.robot.get_global_link_position("lbr_link_3", q)
            z = p[2]
            zsafe = z + zpad
            builder.add_geq_inequality_constraint(f"elbow_safe_{t}", zsafe)

        # Cost: minimize joint velocity
        dQ = builder.get_model_states(self.name, time_deriv=1)
        w_min_vel = 0.1
        builder.add_cost_term("minimize_velocity", w_min_vel * optas.sumsqr(dQ))

        # Cost: minmize joint acceleration
        ddQ = (dQ[:, 1:] - dQ[:, :-1]) / dt
        w_min_acc = 10
        builder.add_cost_term("minimize_acceleration", w_min_acc * optas.sumsqr(ddQ))

        # Constraint: final velocity is zero
        builder.fix_configuration(self.name, t=-1, time_deriv=1)

        solver = optas.CasADiSolver(builder.build()).setup("ipopt")
        return solver

    def is_ready(self):
        return True

    def reset(self, qc, pg, og, qn):
        self.solver.reset_parameters(
            {
                "current_joint_state": qc,
                "position_goal": pg,
                "orientation_goal": og,
                "nominal_joint_state": qn,
            }
        )

    def get_target(self):
        return self.solution

    def plan(self):
        self.solve()
        solution = self.get_target()
        plan = self.solver.interpolate(solution[f"{self.name}/q"], self.duration)
        return plan


def main(gui=True):
    q0 = np.deg2rad([0, 45, 0, -90, 0, -45, 0])

    duration = 4.0  # seconds
    xacro_filename = os.path.join(cwd, "robots", "kuka_lbr", "med7.urdf.xacro")
    planner = SimpleJointSpacePlanner(xacro_filename, "lbr_link_ee", duration)

    qc = q0
    pg = [0.4, 0.3, 0.4]
    og = [0, 1, 0, 0]

    planner.reset(qc, pg, og, q0)
    plan = planner.plan()

    if gui:
        # Play the plan
        t = np.linspace(0.0, duration, round(50 * duration) + 1)
        Q = np.column_stack([plan(ti) for ti in t])
        vis = optas.Visualizer(camera_position=[1.5, 1.5, 1.5])
        vis.grid_floor(num_cells=4, stride=0.5)
        vis.sphere(radius=0.02, position=pg, rgb=[0, 1, 0], alpha=0.5)
        vis.robot_traj(planner.robot, Q, animate=True, duration=duration)
        vis.start()

    return 0


if __name__ == "__main__":
    main()
