import os
import pytest
import optas
import pathlib
import numpy as np
import scipy.linalg as linalg
import urdf_parser_py.urdf as urdf
from scipy.spatial.transform import Rotation as Rot
from .tester_robot_model import RobotModelTester

NUM_RANDOM = 100

TESTS_PATH = pathlib.Path(__file__).parent.resolve()
EXAMPLE_PATH = TESTS_PATH.parent / "example"

###########################################################################
# Helper methods
#


def random_vector(lo=-1, hi=1, n=3):
    return np.random.uniform(-lo, hi, size=(n,))


def isclose(A: np.ndarray, B: np.ndarray, atol=1e-08):
    return np.isclose(A, B, atol=atol).all()


def wrap(a):
    """Wrap angles to [-pi, pi): pi and -pi are the same angle."""
    return (a + np.pi) % (2 * np.pi) - np.pi


###########################################################################
# Tests
#


def test_listify_output():
    class _test_cls:
        @optas.models.listify_output
        def method(self, link, q):
            return 2.0 * q

    tc = _test_cls()

    q = optas.DM([1, 2, 3])
    q_exp = optas.DM([2, 4, 6])
    assert isclose(q_exp.toarray(), tc.method("test", q).toarray())

    q = optas.DM(
        [
            [1, 5],
            [2, 4],
            [3, 3],
        ]
    )
    q_exp = 2.0 * q

    assert isclose(q_exp.toarray(), tc.method("test", q).toarray())


def test_listify_output_two_states():
    class _test_cls:
        @optas.models.listify_output(n_states=2)
        def method(self, link, q, dq, scale=1.0):
            return scale * (q + 2.0 * dq)

    tc = _test_cls()
    q, dq = optas.DM([[1, 5], [2, 4]]), optas.DM([[0, 1], [1, 0]])
    out = tc.method("test", q, dq, 3.0)
    assert isclose(out.toarray(), 3.0 * (q + 2.0 * dq).toarray())
    with pytest.raises(AssertionError, match="same number of columns"):
        tc.method("test", q, dq[:, 0])


class Test_Model:
    def test_get_name(self):
        name = "test"
        dim = 3
        time_deriv = [0, 1]
        symbol = "x"
        dlim = {
            0: ([-1, -1, -1], [1, 1, 1]),
            1: ([0, 0, 0], [1, 1, 2]),
        }
        T = 2

        model = optas.models.Model(name, dim, time_deriv, symbol, dlim, T)

        assert model.get_name() == name

    def test_state_name(self):
        name = "test"
        dim = 3
        time_deriv = [0, 1]
        symbol = "x"
        dlim = {
            0: ([-1, -1, -1], [1, 1, 1]),
            1: ([0, 0, 0], [1, 1, 2]),
        }
        T = 2

        model = optas.models.Model(name, dim, time_deriv, symbol, dlim, T)

        assert model.state_name(0) == "test/x"
        assert model.state_name(1) == "test/dx"

        for _ in range(NUM_RANDOM):
            with pytest.raises(AssertionError):
                n = np.random.randint(2, 10)
                model.state_name(n)

    def test_get_limits(self):
        name = "test"
        dim = 3
        time_deriv = [0, 1]
        symbol = "x"
        dlim = {
            0: ([-1, -1, -1], [1, 1, 1]),
            1: ([0, 0, 0], [1, 1, 2]),
        }
        T = 2

        model = optas.models.Model(name, dim, time_deriv, symbol, dlim, T)

        for td, (lo_exp, hi_exp) in dlim.items():
            lo, hi = model.get_limits(td)
            assert isclose(lo, lo_exp)
            assert isclose(hi, hi_exp)

        for _ in range(NUM_RANDOM):
            with pytest.raises(AssertionError):
                n = np.random.randint(2, 10)
                model.get_limits(n)

    def test_in_limit(self):
        name = "test"
        dim = 3
        time_deriv = [0, 1]
        symbol = "x"
        dlim = {
            0: ([-1, -1, -1], [1, 1, 1]),
            1: ([0, 0, 0], [1, 1, 2]),
        }
        T = 2

        model = optas.models.Model(name, dim, time_deriv, symbol, dlim, T)

        def in_limit_known(x, td):
            lo, hi = dlim[td]
            return np.all(np.logical_and(lo <= x, x <= hi))

        for td in dlim.keys():
            for _ in range(NUM_RANDOM):
                x = np.random.uniform(-1.5, 1.5, size=(dim,))
                print(in_limit_known(x, td))
                print(model.in_limit(x, td).toarray().flatten())
                assert (
                    in_limit_known(x, td) == model.in_limit(x, td).toarray().flatten()
                )


def test_TaskModel():
    name = "test"
    dim = 3
    dlim = {
        0: ([-1, -1, -1], [1, 1, 1]),
    }
    T = 2

    model = optas.TaskModel(name, dim, dlim=dlim, T=T)
    assert model.state_name(0) == "test/y"
    assert model.T == T


def test_TaskModel_discrete():
    name = "test"
    dim = 3
    dlim = {
        0: ([-1, -1, -1], [1, 1, 1]),
    }
    T = 2
    is_discrete = True

    model = optas.TaskModel(name, dim, dlim=dlim, T=T, is_discrete=is_discrete)
    assert model.state_name(0) == "test/y"
    assert model.T == T
    assert model.is_discrete == is_discrete


class TestRobotModel:
    # Setup path to tester robot URDF
    cwd = pathlib.Path(__file__).parent.resolve()  # path to current working directory
    urdf_filename = "tester_robot.urdf"
    urdf_path = os.path.join(cwd, urdf_filename)

    # Setup model
    model = optas.RobotModel(urdf_filename=urdf_path)

    model_expected_joint_names = [
        "joint0",
        "joint1",
        "joint2",
        "eff_joint",
    ]
    model_expected_link_names = ["world", "link1", "link2", "link3", "eff"]
    model_expected_actuated_joint_names = ["joint0", "joint1", "joint2"]

    model_expected_lower_actuated_joint_limits = [-1e9, -1, 0]
    model_expected_upper_actuated_joint_limits = [1e9, 1, 1]
    model_expected_velocity_actuated_joint_limits = [1e9, 1, 1]

    def test_init(self):
        with pytest.raises(AssertionError):
            model = optas.RobotModel()

    def test_get_urdf(self):
        assert isinstance(self.model.get_urdf(), urdf.Robot)

    def test_get_urdf_dirname(self):
        urdf_dirname = self.model.get_urdf_dirname()
        assert isinstance(urdf_dirname, pathlib.Path)
        assert urdf_dirname == self.cwd

    def check_items(self, items_label):
        for model_name in ("model",):
            model = getattr(self, model_name)
            items = getattr(model, items_label)

            expected_items_label = model_name + "_expected_" + items_label
            expected_items = getattr(self, expected_items_label)

            if isinstance(items, list):
                assert len(items) == len(expected_items)
                for item, expected_item in zip(items, expected_items):
                    assert item == expected_item
            elif isinstance(items, optas.DM):
                assert items.shape[0] == len(expected_items)
                for i in range(len(expected_items)):
                    assert isclose(items[i].toarray().flatten(), expected_items[i])

    def test_joint_names(self):
        self.check_items("joint_names")

    def test_link_names(self):
        self.check_items("link_names")

    def test_actuated_joint_names(self):
        self.check_items("actuated_joint_names")

    def check_num(self, label, expected_nums):
        for model_name, expected_num in zip(("model",), expected_nums):
            model = getattr(self, model_name)
            assert getattr(model, label) == expected_num

    def test_ndof(self):
        self.check_num("ndof", [3])

    def test_get_joint_lower_limit(self):
        joint_null = urdf.Joint()
        assert isclose(self.model.get_joint_lower_limit(joint_null), -1e9)

        expected_limits = (-1e9, -1, 0, -1e9)
        for joint, expected_limit in zip(self.model.get_urdf().joints, expected_limits):
            limit = self.model.get_joint_lower_limit(joint)
            assert isclose(limit, expected_limit)

    def test_get_joint_lower_limit(self):
        joint_null = urdf.Joint()
        assert isclose(self.model.get_joint_upper_limit(joint_null), 1e9)

        expected_limits = (1e9, 1, 1, 1e9)
        for joint, expected_limit in zip(self.model.get_urdf().joints, expected_limits):
            limit = self.model.get_joint_upper_limit(joint)
            assert isclose(limit, expected_limit)

    def test_get_velocity_joint_limit(self):
        joint_null = urdf.Joint()
        assert isclose(self.model.get_velocity_joint_limit(joint_null), 1e9)

        expected_limits = (1e9, 1, 1, 1e9)
        for joint, expected_limit in zip(self.model.get_urdf().joints, expected_limits):
            limit = self.model.get_velocity_joint_limit(joint)
            assert isclose(limit, expected_limit)

    def test_lower_actuated_joint_limits(self):
        self.check_items("lower_actuated_joint_limits")

    def test_upper_actuated_joint_limits(self):
        self.check_items("upper_actuated_joint_limits")

    def test_velocity_actuated_joint_limits(self):
        self.check_items("velocity_actuated_joint_limits")

    def test_add_base_frame(self):
        model = optas.RobotModel(urdf_filename=self.urdf_path)
        assert model.get_root_link() == "world"

        model.add_base_frame(
            "test_world",
            xyz=[1, 2, 3],
            rpy=[0, 0, 0.5 * np.pi],
            joint_name="test_joint_name",
        )
        assert model.get_root_link() == "test_world"

    def test_get_root_link(self):
        assert self.model.get_root_link() == "world"
        assert self.model.get_root_link() == "world"

    def test_get_link_visual_origin(self):
        for link in self.model.get_urdf().links:
            xyz, rpy = self.model.get_link_visual_origin(link)
            assert isclose(xyz.toarray().flatten(), np.zeros(3))
            assert isclose(rpy.toarray().flatten(), np.zeros(3))

        for link in self.model.get_urdf().links:
            xyz, rpy = self.model.get_link_visual_origin(link)
            assert isclose(xyz.toarray().flatten(), np.zeros(3))
            assert isclose(rpy.toarray().flatten(), np.zeros(3))

    def test_get_joint_origin(self):
        expected_joint_origins = [
            ([0, 0, 0], [0, 0, 0]),
            ([2, 0, 0], [0, 0, 0]),
            ([1, 0, 0], [0, 0, 0]),
            ([0, 0, 0.5], [0, 0, 0]),
        ]

        for joint, (expected_xyz, expected_rpy) in zip(
            self.model.get_urdf().joints, expected_joint_origins
        ):
            xyz, rpy = self.model.get_joint_origin(joint)
            assert isclose(xyz.toarray().flatten(), expected_xyz)
            assert isclose(rpy.toarray().flatten(), expected_rpy)

        for joint, (expected_xyz, expected_rpy) in zip(
            self.model.get_urdf().joints, expected_joint_origins
        ):
            xyz, rpy = self.model.get_joint_origin(joint)
            assert isclose(xyz.toarray().flatten(), expected_xyz)
            assert isclose(rpy.toarray().flatten(), expected_rpy)

    def test_get_joint_axis(self):
        expected_joint_axis = [0, 0, 1]

        joints = self.model.get_urdf().joints
        for joint in joints[:-1]:
            joint_axis = self.model.get_joint_axis(joint)
            assert isclose(joint_axis.toarray().flatten(), expected_joint_axis)
        joint_axis = self.model.get_joint_axis(joints[-1])
        assert isclose(joint_axis.toarray().flatten(), [1, 0, 0])

        joints = self.model.get_urdf().joints
        for joint in joints[:-1]:
            joint_axis = self.model.get_joint_axis(joint)
            assert isclose(joint_axis.toarray().flatten(), expected_joint_axis)
        joint_axis = self.model.get_joint_axis(joints[-1])
        assert isclose(joint_axis.toarray().flatten(), [1, 0, 0])

    def test_get_actuated_joint_index(self):
        expected_joint_indexes = [0, 1, 2]

        for joint_name, expected_joint_index in zip(
            self.model.actuated_joint_names, expected_joint_indexes
        ):
            joint_index = self.model.get_actuated_joint_index(joint_name)
            assert joint_index == expected_joint_index

        for joint_name, expected_joint_index in zip(
            self.model.actuated_joint_names, expected_joint_indexes
        ):
            joint_index = self.model.get_actuated_joint_index(joint_name)
            assert joint_index == expected_joint_index

    def test_get_random_joint_positions(self):
        for _ in range(NUM_RANDOM):
            qr = self.model.get_random_joint_positions()
            assert isclose(self.model.in_limit(qr, 0).toarray().flatten(), 1)

    def test_get_random_joint_positions_box(self):
        # continuous joint0 is sampled in [-pi, pi]
        Q = self.model.get_random_joint_positions(n=50).toarray()
        assert np.all(np.abs(Q[0]) <= np.pi) and np.ptp(Q[0]) > 1.0

        # every link inside the box, in the root frame (default) or a given base link
        for base_link in [None, "world"]:
            q = self.model.get_random_joint_positions(
                xlim=(0.0, 10.0), base_link=base_link
            )
            for link in self.model.link_names:
                assert self.model.get_global_link_position(link, q)[0] >= 0.0
        with pytest.raises(RuntimeError, match="no joint positions"):
            self.model.get_random_joint_positions(zlim=(100.0, 101.0))

    def test_qddlim(self):
        model = optas.RobotModel(
            urdf_filename=self.urdf_path, time_derivs=[0, 1, 2], qddlim=np.ones(3)
        )
        lo, up = model.get_limits(2)
        assert isclose(up.toarray().flatten(), 1.0) and isclose(
            lo.toarray().flatten(), -1.0
        )

    def test_list_function_shape_error(self):
        T = self.model.get_global_link_transform_function("eff", n=2)
        with pytest.raises(AssertionError, match="expected input with 2 columns"):
            T(np.zeros((3, 3)))

    def test_geometric_jacobian_function_numpy_output(self):
        J = self.model.get_global_link_geometric_jacobian_function(
            "eff", numpy_output=True
        )
        assert isinstance(J(np.zeros(3)), np.ndarray)

    def test_get_random_pose_in_global_link(self):
        with pytest.raises(TypeError):
            self.model.get_random_pose_in_global_link()

        max_radius = np.linalg.norm([3, 0, 1.5])  # prismatic joint at upper limit

        for _ in range(NUM_RANDOM):
            for link_name in self.model.link_names:
                T = self.model.get_random_pose_in_global_link(link_name)
                assert np.linalg.norm(T[:3, 3].toarray().flatten()) <= max_radius

    def test_get_global_link_transform_function_numpy_output(self):
        link_name = self.model.link_names[-1]
        q = self.model.get_random_joint_positions().toarray()
        Tr = self.model.get_global_link_transform_function(link_name, numpy_output=True)
        T = Tr(q)
        assert isinstance(T, np.ndarray)

        q = optas.SX.sym("q", q.shape[0])
        with pytest.raises(AssertionError):
            T = Tr(q)


class Robot:
    """Model under test, its roboticstoolbox reference, and a link/base pair for
    relative checks. The base must not be adjacent to the link: a constant offset
    can't tell inv(T_B) @ T_L apart from other compositions of the two transforms."""

    def __init__(self, urdf_path, rel_link, rel_base, num):
        self.model = optas.RobotModel(urdf_filename=str(urdf_path))
        self.ref = RobotModelTester(str(urdf_path))
        self.root = self.model.get_root_link()
        self.rel_link, self.rel_base, self.num = rel_link, rel_base, num

    def transform(self, q, link, base):
        """Reference transform of link in the base frame."""
        T = lambda name: self.ref.fkine(q, end=name).A
        return np.linalg.inv(T(base)) @ T(link)

    def jacobian(self, q, link, base, kind, h=1e-6):
        """Reference Jacobian of link relative to base, by central differences of the
        reference relative pose T_rel: linear d(p_rel)/dq, angular w_rel (base frame)
        with dR_rel/dq_i = [w_i]x R_rel, and analytical angular d(rpy_rel)/dq."""
        T = lambda q: self.transform(q, link, base)
        rpy = lambda q: Rot.from_matrix(T(q)[:3, :3]).as_euler("xyz")
        R = T(q)[:3, :3]
        lin, ang, J_rpy = [], [], []
        for i, d in enumerate(h * np.eye(len(q))):
            a, b = q + d, q - d
            step = (a - b)[i]  # the step actually taken: q + h is inexact for large q
            Ta, Tb = T(a), T(b)
            lin.append((Ta[:3, 3] - Tb[:3, 3]) / step)
            W = (Ta[:3, :3] - Tb[:3, :3]) / step @ R.T
            ang.append([W[2, 1], W[0, 2], W[1, 0]])
            J_rpy.append(wrap(rpy(a) - rpy(b)) / step)
        lin, ang, J_rpy = (np.column_stack(c) for c in (lin, ang, J_rpy))
        return {
            "geometric": np.vstack([lin, ang]),
            "analytical": np.vstack([lin, J_rpy]),
            "linear": lin,
            "angular_geometric": ang,
            "angular_analytical": J_rpy,
        }[kind]


# The planar tester robot, and the KUKA LWR whose mixed joint axes catch
# rotation-order and axis mix-ups that a planar robot can't
ROBOTS = {
    "tester": Robot(TESTS_PATH / "tester_robot.urdf", "eff", "link1", NUM_RANDOM),
    "kuka_lwr": Robot(
        EXAMPLE_PATH / "robots" / "kuka_lwr" / "kuka_lwr.urdf",
        "end_effector",
        "lwr_arm_2_link",
        NUM_RANDOM // 5,
    ),
}

POSES = {
    "transform": lambda T: T,
    "position": lambda T: T[:3, 3],
    "rotation": lambda T: T[:3, :3],
    "quaternion": lambda T: Rot.from_matrix(T[:3, :3]).as_quat(),
    "rpy": lambda T: Rot.from_matrix(T[:3, :3]).as_euler("xyz"),
}
JACOBIANS = [
    "geometric",
    "analytical",
    "linear",
    "angular_geometric",
    "angular_analytical",
]
# Axis given by name, or as an (unnormalized) vector in the link frame
AXES = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "vector": [1, 2, 3]}


@pytest.mark.parametrize("frame", ["global", "relative"])
@pytest.mark.parametrize("robot", ROBOTS.values(), ids=ROBOTS.keys())
class TestKinematics:
    """Compare get_global_link_<name> (every link, root base) and get_link_<name>
    (the robot's link/base pair), and their _function versions, with roboticstoolbox."""

    def _check(self, robot, frame, name, expected, *args):
        model = robot.model
        if frame == "global":
            pairs = [(link, robot.root) for link in model.link_names]
            get = lambda link, base, q: getattr(model, f"get_global_link_{name}")(
                link, q, *args
            )
            fun = lambda link, base, n: getattr(
                model, f"get_global_link_{name}_function"
            )(link, *args, n=n)
        else:
            pairs = [(robot.rel_link, robot.rel_base)]
            get = lambda link, base, q: getattr(model, f"get_link_{name}")(
                link, q, *args, base
            )
            fun = lambda link, base, n: getattr(model, f"get_link_{name}_function")(
                link, *args, base, n=n
            )

        def assert_close(out, exp):
            out, exp = np.asarray(out).flatten(), np.asarray(exp).flatten()
            if name == "rpy":  # e.g. a roll of pi or -pi
                out = exp + wrap(out - exp)
            # q and -q are the same quaternion
            assert isclose(out, exp, 1e-6) or (
                name == "quaternion" and isclose(out, -exp, 1e-6)
            )

        for link, base in pairs:
            for _ in range(robot.num // 10):
                n = np.random.randint(2, 10)
                q = model.get_random_joint_positions(n=n).toarray()
                out = fun(link, base, n)(q)
                for i in range(n):
                    exp = expected(q[:, i], link, base)
                    assert_close(get(link, base, q[:, i]).toarray(), exp)
                    out_i = out[i] if isinstance(out, list) else out[:, i]
                    assert_close(out_i.toarray(), exp)
            if link != base:  # the root's pose is constant, returned as DM
                q = optas.SX.sym("q", model.ndof)
                assert isinstance(get(link, base, q), optas.SX)

    @pytest.mark.parametrize("kind", POSES)
    def test_pose(self, robot, frame, kind):
        expected = lambda q, link, base: POSES[kind](robot.transform(q, link, base))
        self._check(robot, frame, kind, expected)

    @pytest.mark.parametrize("kind", JACOBIANS)
    def test_jacobian(self, robot, frame, kind):
        expected = lambda q, link, base: robot.jacobian(q, link, base, kind)
        self._check(robot, frame, f"{kind}_jacobian", expected)

    @pytest.mark.parametrize("axis", AXES)
    def test_axis(self, robot, frame, axis):
        a = np.array(AXES[axis]) / np.linalg.norm(AXES[axis])
        expected = lambda q, link, base: robot.transform(q, link, base)[:3, :3] @ a
        arg = axis if axis != "vector" else optas.DM(AXES[axis])
        self._check(robot, frame, "axis", expected, arg)


def lagrange_tau(model, gravity):
    """Joint torques from the Lagrangian, d/dt(dL/dqd) - dL/dq, with the kinetic and
    potential energy of every link built from the forward kinematics."""
    q, qd, qdd = (optas.SX.sym(name, model.ndof) for name in ("q", "qd", "qdd"))
    K, U = 0, 0
    for link in model.urdf.links:
        if link.inertial is None:
            continue
        origin = link.inertial.origin
        c = optas.DM(origin.xyz) if origin else optas.DM.zeros(3)
        Ri = optas.spatialmath.rpy2r(
            optas.DM(origin.rpy) if origin else optas.DM.zeros(3)
        )
        T = model.get_global_link_transform(link.name, q)
        R = T[:3, :3]
        pc = R @ c + T[:3, 3]  # centre of mass
        v = optas.jacobian(pc, q) @ qd
        w = model.get_global_link_angular_geometric_jacobian(link.name, q) @ qd
        I = R @ Ri @ optas.DM(link.inertial.inertia.to_matrix()) @ Ri.T @ R.T
        m = link.inertial.mass
        K += 0.5 * m * optas.dot(v, v) + 0.5 * optas.dot(w, I @ w)
        U -= m * optas.dot(optas.DM(gravity), pc)
    dK = optas.gradient(K, qd)
    tau = (
        optas.jacobian(dK, q) @ qd
        + optas.jacobian(dK, qd) @ qdd
        - optas.gradient(K, q)
        + optas.gradient(U, q)
    )
    return optas.Function("tau", [q, qd, qdd], [tau])


class TestRnea:
    # revolute, prismatic and revolute joints with a side branch; and the KUKA LWR, whose
    # inertial frames are rotated and whose chain starts with a revolute joint
    URDFS = {
        "dynamics": TESTS_PATH / "tester_robot_dynamics.urdf",
        "kuka_lwr": EXAMPLE_PATH / "robots" / "kuka_lwr" / "kuka_lwr.urdf",
        "planar": TESTS_PATH / "tester_robot_planar.urdf",
    }
    GRAVITY = [None, [1.0, -2.0, -9.0]]  # default (-9.81 along z), and tilted

    def test_symbolic(self):
        model = optas.RobotModel(urdf_filename=str(self.URDFS["dynamics"]))
        q, qd, qdd = (optas.SX.sym(name, model.ndof) for name in ("q", "qd", "qdd"))
        assert isinstance(model.rnea(q, qd, qdd), optas.SX)

    @pytest.mark.parametrize("gravity", GRAVITY)
    @pytest.mark.parametrize("name", URDFS)
    def test_lagrangian(self, name, gravity):
        model = optas.RobotModel(urdf_filename=str(self.URDFS[name]))
        expected = lagrange_tau(
            model, [0.0, 0.0, -9.81] if gravity is None else gravity
        )
        for _ in range(NUM_RANDOM // 5):
            q, qd, qdd = (np.random.uniform(-1, 1, model.ndof) for _ in range(3))
            args = (q, qd, qdd) if gravity is None else (q, qd, qdd, gravity)
            tau = model.rnea(*args).toarray().flatten()
            assert isclose(tau, expected(q, qd, qdd).toarray().flatten())

    def test_roboticstoolbox(self):
        urdf_path = str(TESTS_PATH / "tester_robot_revolute.urdf")
        model = optas.RobotModel(urdf_filename=urdf_path)
        reference = RobotModelTester(urdf_path)
        for _ in range(NUM_RANDOM):
            q, qd, qdd = (np.random.uniform(-1, 1, model.ndof) for _ in range(3))
            tau = model.rnea(q, qd, qdd).toarray().flatten()
            assert isclose(tau, reference.rne(q, qd, qdd))


class TestLog:
    # The KUKA end effector, globally and relative to a link that moves with q
    model = optas.RobotModel(
        urdf_filename=str(EXAMPLE_PATH / "robots" / "kuka_lwr" / "kuka_lwr.urdf")
    )
    LINK, BASE = "end_effector", "lwr_arm_2_link"

    def methods(self, frame, R_target):
        m, link, base = self.model, self.LINK, self.BASE
        if frame == "global":
            R = lambda q: m.get_global_link_rotation(link, q)
            log = lambda q: m.get_global_link_log(link, q, R_target)
            jac = lambda q: m.get_global_link_log_jacobian(link, q, R_target)
            funs = (
                m.get_global_link_log_function,
                m.get_global_link_log_jacobian_function,
            )
            funs = [f(link) for f in funs]
        else:
            R = lambda q: m.get_link_rotation(link, q, base)
            log = lambda q: m.get_link_log(link, q, base, R_target)
            jac = lambda q: m.get_link_log_jacobian(link, q, base, R_target)
            funs = (m.get_link_log_function, m.get_link_log_jacobian_function)
            funs = [f(link, base) for f in funs]
        return R, log, jac, funs

    @pytest.mark.parametrize("target", [False, True])
    @pytest.mark.parametrize("frame", ["global", "relative"])
    def test_log(self, frame, target):
        R_target = Rot.random().as_matrix() if target else None
        R, log, jac, (log_fun, jac_fun) = self.methods(frame, R_target)
        q = optas.SX.sym("q", self.model.ndof)
        # log3 is checked against scipy and jlog3 against finite differences in
        # test_spatialmath; here the Jacobian is checked against differentiating log
        check = optas.Function(
            "check", [q], [R(q), log(q), jac(q), optas.jacobian(log(q), q)]
        )
        for _ in range(NUM_RANDOM // 5):
            qi = self.model.get_random_joint_positions().toarray().flatten()
            Ri, e, J, J_ad = [a.toarray() for a in check(qi)]
            Re = Ri if R_target is None else R_target.T @ Ri
            expected = Rot.from_matrix(Re).as_rotvec()
            if np.linalg.norm(expected) > 3.0:  # near pi, the log map is singular
                continue
            assert isclose(e.flatten(), expected)
            assert isclose(J, J_ad, 1e-6)
            if R_target is None:
                assert isclose(log_fun(qi).toarray(), e)
                assert isclose(jac_fun(qi).toarray(), J)

    def test_at_target(self):
        # Zero error at the target, and a finite Jacobian there
        q = self.model.get_random_joint_positions()
        R = self.model.get_global_link_rotation(self.LINK, q)
        assert isclose(self.model.get_global_link_log(self.LINK, q, R).full(), 0.0)
        J = self.model.get_global_link_log_jacobian(self.LINK, q, R).full()
        Jw = self.model.get_global_link_angular_geometric_jacobian(self.LINK, q).full()
        assert isclose(J, R.full().T @ Jw)  # jlog3(0) is the identity


class TestJacobianDerivatives:
    """dJ/dt, dJ/dt dq and dJ/dq of every Jacobian kind, global and relative to a base
    that moves with q, against CasADi's differentiation of the Jacobian."""

    # A link and a base for each robot: the planar robot (planar, revolute and
    # prismatic joints), the dynamics tester with the base on a side branch, and the KUKA
    ROBOTS = {
        "planar": (TESTS_PATH / "tester_robot_planar.urdf", "arm2", "chassis"),
        "dynamics": (TESTS_PATH / "tester_robot_dynamics.urdf", "link3", "sensor"),
        "kuka_lwr": (
            EXAMPLE_PATH / "robots" / "kuka_lwr" / "kuka_lwr.urdf",
            "end_effector",
            "lwr_arm_2_link",
        ),
    }
    KINDS = optas.RobotModel.JACOBIAN_KINDS
    models = {}

    def setup(self, name, frame, kind, target):
        if name not in self.models:
            self.models[name] = optas.RobotModel(
                urdf_filename=str(self.ROBOTS[name][0])
            )
        model, (_, link, base) = self.models[name], self.ROBOTS[name]
        R_target = Rot.random().as_matrix() if target else None
        args = () if R_target is None else (R_target,)
        if frame == "global":
            prefix, base_args = "get_global_link", ()
        else:
            prefix, base_args = "get_link", (base,)
        method = lambda name: getattr(model, f"{prefix}_{name}")
        get = {
            "J": lambda q: method(f"{kind}_jacobian")(link, q, *base_args, *args),
            "dJ": lambda q, dq: method("jacobian_dot")(
                link, q, dq, *base_args, kind=kind, R_target=R_target
            ),
            "dJdq": lambda q, dq: method("jacobian_dot_times_dq")(
                link, q, dq, *base_args, kind=kind, R_target=R_target
            ),
            "H": lambda q: method("jacobian_hessian")(
                link, q, *base_args, kind=kind, R_target=R_target
            ),
        }
        functions = lambda n: {
            label: method(f"{name}_function")(link, *base_args, kind=kind, n=n)
            for label, name in (
                ("dJ", "jacobian_dot"),
                ("dJdq", "jacobian_dot_times_dq"),
                ("H", "jacobian_hessian"),
            )
        }
        return model, link, base, R_target, get, functions

    def valid(self, model, link, base, frame, kind, R_target, q):
        """Away from the singularities: a pitch of +-90 degrees and a log of angle pi"""
        R = model.get_global_link_rotation(link, q).full()
        if frame == "relative":
            R = model.get_global_link_rotation(base, q).full().T @ R
        if kind.endswith("analytical"):
            return abs(np.cos(Rot.from_matrix(R).as_euler("xyz")[1])) > 0.1
        if kind == "log":
            Re = R if R_target is None else R_target.T @ R
            return np.linalg.norm(Rot.from_matrix(Re).as_rotvec()) < 3.0
        return True

    @pytest.mark.parametrize(
        "kind,target", [(k, False) for k in KINDS] + [("log", True)]
    )
    @pytest.mark.parametrize("frame", ["global", "relative"])
    @pytest.mark.parametrize("name", ROBOTS)
    def test_derivatives(self, name, frame, kind, target):
        model, link, base, R_target, get, _ = self.setup(name, frame, kind, target)
        n = model.ndof
        q, dq = optas.SX.sym("q", n), optas.SX.sym("dq", n)
        J = get["J"](q)
        rows = J.shape[0]
        H_ad = optas.jacobian(optas.vec(J), q)
        H_ad = optas.horzcat(*[optas.reshape(H_ad[:, k], rows, n) for k in range(n)])
        dJ_ad = optas.reshape(optas.jtimes(optas.vec(J), q, dq), rows, n)
        outputs = [get["dJ"](q, dq), get["dJdq"](q, dq), get["H"](q)]
        assert all(isinstance(out, optas.SX) for out in outputs)
        check = optas.Function("check", [q, dq], outputs + [dJ_ad, H_ad])
        for _ in range(NUM_RANDOM // 10):
            qi, dqi = np.random.uniform(-1.5, 1.5, (2, n))
            if not self.valid(model, link, base, frame, kind, R_target, qi):
                continue
            dJ, dJdq, H, dJ_exp, H_exp = [a.full() for a in check(qi, dqi)]
            assert dJ.shape == (rows, n) and H.shape == (rows, n * n)
            assert isclose(dJ, dJ_exp, 1e-7)
            assert isclose(dJdq.flatten(), dJ_exp @ dqi, 1e-7)
            assert isclose(H, H_exp, 1e-7)
            # dJ/dt = sum_k dJ/dq_k dq_k
            assert isclose(dJ, H @ np.kron(dqi, np.eye(n)).T, 1e-7)

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("frame", ["global", "relative"])
    def test_functions(self, frame, kind):
        # The _function versions (n = 1 and a trajectory of 3) and trajectories passed
        # to the methods, against the methods at single joint states
        model, link, base, _, get, functions = self.setup(
            "kuka_lwr", frame, kind, False
        )
        Q, DQ = np.random.uniform(-1, 1, (2, model.ndof, 3))
        single, trajectory = functions(1), functions(3)
        dJ = [get["dJ"](Q[:, i], DQ[:, i]).full() for i in range(3)]
        dJdq = [get["dJdq"](Q[:, i], DQ[:, i]).full().flatten() for i in range(3)]
        H = [get["H"](Q[:, i]).full() for i in range(3)]
        for i in range(3):
            assert isclose(single["dJ"](Q[:, i], DQ[:, i]).full(), dJ[i])
            assert isclose(single["dJdq"](Q[:, i], DQ[:, i]).full().flatten(), dJdq[i])
            assert isclose(single["H"](Q[:, i]).full(), H[i])
            assert isclose(trajectory["dJ"](Q, DQ)[i].full(), dJ[i])
            assert isclose(trajectory["dJdq"](Q, DQ).full()[:, i], dJdq[i])
            assert isclose(trajectory["H"](Q)[i].full(), H[i])
            assert isclose(get["dJ"](Q, DQ)[i].full(), dJ[i])
            assert isclose(get["dJdq"](Q, DQ).full()[:, i], dJdq[i])
            assert isclose(get["H"](Q)[i].full(), H[i])

    @pytest.mark.parametrize(
        "kind,target", [(k, False) for k in KINDS] + [("log", True)]
    )
    @pytest.mark.parametrize("frame", ["global", "relative"])
    def test_jacobian_kind(self, frame, kind, target):
        # get_*_link_jacobian(..., kind) and its _function versions give the Jacobian of
        # get_*_link_<kind>_jacobian, also for trajectories
        model, link, base, R_target, get, _ = self.setup(
            "kuka_lwr", frame, kind, target
        )
        if frame == "global":
            J = lambda q: model.get_global_link_jacobian(link, q, kind, R_target)
            fun = lambda n: model.get_global_link_jacobian_function(link, kind, n=n)
        else:
            J = lambda q: model.get_link_jacobian(link, q, base, kind, R_target)
            fun = lambda n: model.get_link_jacobian_function(link, base, kind, n=n)
        Q = np.random.uniform(-1, 1, (model.ndof, 3))
        expected = [get["J"](Q[:, i]).full() for i in range(3)]
        for i in range(3):
            assert isclose(J(Q[:, i]).full(), expected[i])
            assert isclose(J(Q)[i].full(), expected[i])
            if not target:
                assert isclose(fun(1)(Q[:, i]).full(), expected[i])
                assert isclose(fun(3)(Q)[i].full(), expected[i])
        assert isinstance(J(optas.SX.sym("q", model.ndof)), optas.SX)

    def test_numpy_output(self):
        model = optas.RobotModel(urdf_filename=str(self.ROBOTS["kuka_lwr"][0]))
        link, q, dq = "end_effector", np.zeros(model.ndof), np.ones(model.ndof)
        f = model.get_global_link_jacobian_dot_times_dq_function(
            link, numpy_output=True
        )
        assert isinstance(f(q, dq), np.ndarray) and f(q, dq).shape == (6,)
        f = model.get_global_link_jacobian_dot_function(link, n=2, numpy_output=True)
        out = f(np.zeros((model.ndof, 2)), np.ones((model.ndof, 2)))
        assert isinstance(out, list) and out[0].shape == (6, model.ndof)

    def test_unknown_kind(self):
        model = optas.RobotModel(urdf_filename=str(self.ROBOTS["planar"][0]))
        with pytest.raises(AssertionError, match="kind must be one of"):
            model.get_global_link_jacobian_hessian("arm2", np.zeros(model.ndof), "rpy")
        with pytest.raises(AssertionError, match="kind must be one of"):
            model.get_link_jacobian("arm2", np.zeros(model.ndof), "chassis", "rpy")
        with pytest.raises(AssertionError, match="R_target is for"):
            model.get_global_link_jacobian(
                "arm2", np.zeros(model.ndof), R_target=np.eye(3)
            )


class TestPlanarJoint:
    # A planar base with a tilted axis and an origin offset, then an arm
    model = optas.RobotModel(urdf_filename=str(TESTS_PATH / "tester_robot_planar.urdf"))

    def test_expansion(self):
        names = ["base_x", "base_y", "base_theta", "joint1", "joint2"]
        assert self.model.actuated_joint_names == names
        assert {"base_x_link", "base_y_link"} <= set(self.model.link_names)
        assert isclose(self.model.lower_actuated_joint_limits[:3].full(), -1e9)
        assert isclose(self.model.upper_actuated_joint_limits[:3].full(), 1e9)
        assert isclose(self.model.velocity_actuated_joint_limits[:3].full(), 2.0)

    def test_transform(self):
        o = Rot.from_euler("xyz", [0.2, -0.1, 0.3]).as_matrix()  # planar joint origin
        n = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
        for _ in range(NUM_RANDOM // 5):
            q = np.random.uniform(-2, 2, self.model.ndof)
            T = self.model.get_global_link_transform("chassis", q).toarray()
            p = np.array([0.5, -0.2, 0.1]) + o @ (q[0] * self.U + q[1] * self.V)
            assert isclose(T[:3, 3], p)
            assert isclose(T[:3, :3], o @ Rot.from_rotvec(q[2] * n).as_matrix())

    # Directions in the plane normal to (0, 1, 1): x is least aligned with it
    U = np.array([1.0, 0.0, 0.0])
    V = np.cross(np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0), U)

    def test_jacobian(self):
        # Linear part: dp/dq. Angular part: each column r of R moves as dr/dq_i = w_i x r
        q = optas.SX.sym("q", self.model.ndof)
        for link in ["chassis", "arm2"]:
            T = self.model.get_global_link_transform(link, q)
            J = self.model.get_global_link_geometric_jacobian(link, q)
            outputs = [T, J, optas.jacobian(T[:3, 3], q)]
            outputs += [optas.jacobian(T[:3, k], q) for k in range(3)]
            check = optas.Function("check", [q], outputs)
            for _ in range(NUM_RANDOM // 10):
                T, J, Jp, *dR = [
                    a.toarray() for a in check(np.random.uniform(-2, 2, 5))
                ]
                assert isclose(J[:3], Jp)
                for k in range(3):
                    assert isclose(dR[k], np.cross(J[3:].T, T[:3, k]).T)

    def test_relative_jacobian(self):
        # The arm relative to the moving chassis: the base joints don't move it
        q = optas.SX.sym("q", self.model.ndof)
        J = self.model.get_link_geometric_jacobian("arm2", q, "chassis")
        p = self.model.get_link_position("arm2", q, "chassis")
        check = optas.Function("check", [q], [J, optas.jacobian(p, q)])
        for _ in range(NUM_RANDOM // 10):
            J, Jp = [a.toarray() for a in check(np.random.uniform(-2, 2, 5))]
            assert isclose(J[:, :3], 0.0)
            assert isclose(J[:3], Jp)

    def test_default_axis(self):
        urdf = """<robot name="r"><link name="a"/><link name="b"/>
            <joint name="j" type="planar"><parent link="a"/><child link="b"/></joint>
            </robot>"""
        model = optas.RobotModel(urdf_string=urdf)
        axes = [model.get_joint_axis(model.urdf.joint_map[f"j_{s}"]) for s in "xy"]
        axes.append(model.get_joint_axis(model.urdf.joint_map["j_theta"]))
        assert isclose(np.hstack([a.full() for a in axes]), np.eye(3)[:, [1, 2, 0]])


class TestDualArm:
    optas_path = pathlib.Path(
        __file__
    ).parent.parent.resolve()  # path to current working directory
    examples_path = optas_path / "example"
    nextage_urdf_path = examples_path / "robots" / "nextage" / "nextage.urdf"

    model = optas.RobotModel(urdf_filename=str(nextage_urdf_path.absolute()))

    tester_robot_model = RobotModelTester(str(nextage_urdf_path.absolute()))

    def test_dual_arm(self):
        for _ in range(NUM_RANDOM):
            q = self.model.get_random_joint_positions().toarray().flatten()
            expected_fkine = [
                np.array(fk) for fk in self.tester_robot_model.fkine_all(q)
            ]
            for link_name, expected_T in zip(self.model.link_names, expected_fkine[1:]):
                T = self.model.get_global_link_transform(link_name, q).toarray()
                assert isclose(T, expected_T)
