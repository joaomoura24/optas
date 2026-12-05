"""! @brief Several Model classes are defined."""

import os
import functools
import pathlib

import casadi as cs

from typing import Callable, Optional, Union

# https://pypi.org/project/urdf-parser-py
from urdf_parser_py.urdf import URDF, Joint, JointLimit, Link, Pose

from .spatialmath import *


def listify_output(fun: Callable = None, *, n_states: int = 1) -> Callable:
    """! Decorator that handles the output of Model methods.

    Used as @listify_output, or as @listify_output(n_states=2) for a method that takes
    a joint velocity right after q (e.g. q, dq), given with as many columns as q.

    @param fun A method from a Model sub-class.
    @param n_states Number of joint state arguments, starting with q.
    """
    if fun is None:
        return functools.partial(listify_output, n_states=n_states)

    @functools.wraps(fun)
    def listify(*args, **kwargs):
        args = list(args)  # makes concatenation easier later

        # Handle cases where a list is required
        output = None
        if len(args) > 1:
            q = args[2]  # joint states are always given at index 2
            states = args[2 : 2 + n_states]

            # Check if q is a trajectory
            if q.shape[1] > 1:
                assert all(
                    s.shape[1] == q.shape[1] for s in states
                ), "joint states must have the same number of columns"
                # Convert output to list
                output = []
                for i in range(q.shape[1]):
                    args_ = args[:2] + [s[:, i] for s in states] + args[2 + n_states :]
                    output.append(fun(*args_, **kwargs))

                # Merge list when elements are vectors
                if output[0].shape[1] == 1:
                    output = cs.horzcat(*output)

        # When list wasn't required (i.e. output is still None), just evaluate function
        if output is None:
            output = fun(*args, **kwargs)

        return output

    return listify


class Model:
    """! The Model base class.
    Defines the base class utilized by all models.
    """

    def __init__(
        self,
        name: str,
        dim: int,
        time_derivs: Union[None, List[int]],
        symbol: str,
        dlim: Union[None, Dict[int, Tuple[List[float]]]],
        T: Union[None, int],
    ):
        """! The Model base class initializer.

        @param name The name of the model.
        @param dim Model dimension (for robots this is ndof).
        @param time_derivs Time derivatives required for model, 0 means not time derivative, 1 means first derivative wrt to time is required, etc. Default is [0].
        @param symbol A short symbol to represent the model.
        @param dlim Limits on each time derivative, index should correspond to a time derivative (i.e. 0, 1, ...) and the value should be a tuple of two lists containing the lower and upper bounds.
        @param T Number of time steps of this model, instead of the one given to the OptimizationBuilder. Default is None (the builder's).

        @return An instance of the Model class.
        """

        ## The name of the model.
        self.name = name

        ## Model dimension.
        self.dim = dim

        ## Time derivatives required for the model.
        self.time_derivs = [0] if time_derivs is None else list(time_derivs)

        ## A short symbol to represent the model.
        self.symbol = symbol

        ## Model limits
        self.dlim = {} if dlim is None else dlim

        ## Number of time steps
        self.T = T

        ## When True, the variables are treated as discrete variables.
        self.is_discrete = False

    def get_name(self) -> str:
        """! Return the name of the model.

        @return Name of the model.
        """
        return self.name

    def state_name(self, time_deriv: int) -> str:
        """! Return the state name.

        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.)
        @return The state name in the form {name}/{d}{symbol}, where "name" is the model name, d is a string given by 'd'*time_deriv, and symbol is the symbol for the model state.
        """
        assert (
            time_deriv in self.time_derivs
        ), f"Given time derivative time_deriv={time_deriv} is not recognized, only allowed {self.time_derivs}"
        return self.name + "/" + "d" * time_deriv + self.symbol

    def get_limits(self, time_deriv: int) -> Tuple[ArrayType]:
        """! Return the model limits.

        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.)
        @return lower The model lower limit.
        @return upper The model upper limit.
        """
        assert (
            time_deriv in self.time_derivs
        ), f"Given time derivative time_deriv={time_deriv} is not recognized, only allowed {self.time_derivs}"
        assert (
            time_deriv in self.dlim.keys()
        ), f"Limit for time derivative time_deriv={time_deriv} has not been given"
        return self.dlim[time_deriv]

    def in_limit(self, x: ArrayType, time_deriv: int) -> cs.DM:
        """! Check if array is within model limits.

        @param x The array containing values to be checked.
        @param time_deriv The time-deriviative required (i.e. position is 0, velocity is 1, etc.)
        @return Returns DM(1) if the array x is within the model limits, DM(0) otherwise.
        """
        lo, up = self.get_limits(time_deriv)
        return cs.logic_all(cs.logic_and(lo <= x, x <= up))


class TaskModel(Model):
    """! Model class for tasks, e.g. position trajectory."""

    def __init__(
        self,
        name: str,
        dim: int,
        time_derivs: Union[None, List[int]] = None,
        symbol: str = "y",
        dlim: Union[None, Dict[int, Tuple[List[float]]]] = None,
        T: Union[None, int] = None,
        is_discrete: bool = False,
    ):
        """! Task model initializer.

        @param name The name of the model.
        @param dim Model dimension.
        @param time_derivs Time derivatives required for model, 0 means not time derivative, 1 means first derivative wrt to time is required, etc. Default is [0].
        @param symbol A short symbol to represent the model.
        @param dlim Limits on each time derivative, index should correspond to a time derivative (i.e. 0, 1, ...) and the value should be a tuple of two lists containing the lower and upper bounds.
        @param T Number of time steps of this model, instead of the one given to the OptimizationBuilder. Default is None (the builder's).
        @param is_discrete When True, the variables are treated as discrete variables.
        """

        super().__init__(name, dim, time_derivs, symbol, dlim, T)
        self.is_discrete = is_discrete


class JointTypeNotSupported(NotImplementedError):
    """! Exception to be thrown when a joint type is not supported."""

    def __init__(self, joint_type: str):
        """! Initializer for the JointTypeNotSupported exception.

        @param joint_type The joint type given
        @return An instance of the exception class.
        """

        msg = f"{joint_type} joints are currently not supported\n"
        msg += "if you require this joint type please raise an issue at "
        msg += "https://github.com/joaomoura24/optas/issues"
        super().__init__(msg)


def _expand_planar(urdf: URDF) -> URDF:
    """! Replace each planar joint by two prismatic joints and a continuous joint.

    A planar joint moves its child in the plane normal to its axis. In its place in the
    joint order come {name}_x and {name}_y (prismatic, along two orthogonal directions u
    and v = axis x u in that plane) and {name}_theta (continuous, about the axis), chained
    through the massless links {name}_x_link and {name}_y_link, so q holds (x, y, theta).
    Positions are unlimited; the velocity and effort limits are copied to all three.

    @param urdf The parsed URDF.
    @return The URDF itself when it has no planar joint, otherwise a rebuilt copy.
    """
    if all(jnt.type != "planar" for jnt in urdf.joints):
        return urdf

    new = URDF(name=urdf.name)
    for material in urdf.materials:
        new.add_aggregate("material", material)
    for link in urdf.links:
        new.add_link(link)

    for jnt in urdf.joints:
        if jnt.type != "planar":
            new.add_joint(jnt)
            continue
        n = unit(cs.DM(jnt.axis if jnt.axis is not None else [1.0, 0.0, 0.0]))
        e = cs.DM.zeros(3)
        e[min(range(3), key=lambda k: abs(float(n[k])))] = 1.0  # least aligned with n
        u = unit(e - cs.dot(e, n) * n)
        v = cs.cross(n, u)
        limit = None
        if jnt.limit is not None:
            limit = JointLimit(effort=jnt.limit.effort, velocity=jnt.limit.velocity)
        x_link, y_link = f"{jnt.name}_x_link", f"{jnt.name}_y_link"
        new.add_link(Link(name=x_link))
        new.add_link(Link(name=y_link))
        parts = [
            ("x", "prismatic", jnt.parent, x_link, u, jnt.origin),
            ("y", "prismatic", x_link, y_link, v, None),
            ("theta", "continuous", y_link, jnt.child, n, None),
        ]
        for suffix, joint_type, parent, child, axis, origin in parts:
            new.add_joint(
                Joint(
                    name=f"{jnt.name}_{suffix}",
                    parent=parent,
                    child=child,
                    joint_type=joint_type,
                    axis=axis.full().ravel().tolist(),
                    origin=origin,
                    limit=limit,
                )
            )
    return new


class RobotModel(Model):
    """! A class that defines a robot model. Many methods here model the robot kinematics."""

    def __init__(
        self,
        urdf_filename: Union[None, str] = None,
        urdf_string: Union[None, str] = None,
        xacro_filename: Union[None, str] = None,
        name: Union[None, str] = None,
        time_derivs: Union[None, List[int]] = None,
        qddlim: Union[None, ArrayType] = None,
        T: Union[None, int] = None,
    ):
        """! Initializer for the robot model class.

                Note, at least one of the parameters urdf_filename, urdf_string, or xacro_filename must be specified.

        @param urdf_filename Filename for a URDF.
        @param urdf_string URDF as a string.
        @param xacro_filename Filename for a xacro file.
        @param name Name of the robot model.
        @param time_derivs Time derivatives required for model, 0 means not time derivative, 1 means first derivative wrt to time is required, etc. Default is [0].
        @param qddlim Optionally specify limits on the joint acceleration.
        @param T Number of time steps of this model, instead of the one given to the OptimizationBuilder. Default is None (the builder's).
        """

        # If xacro is passed then convert to urdf string

        ## Filename for xacro file.
        self.xacro_filename = xacro_filename
        if xacro_filename is not None:
            import xacro  # optional dependency: pip install 'pyoptas[xacro]'

            try:
                urdf_string = xacro.process(xacro_filename)
            except AttributeError:
                from io import StringIO

                xml = xacro.process_file(xacro_filename)
                str_io = StringIO()
                xml.writexml(str_io)
                urdf_string = str_io.getvalue()

        # Load URDF

        ## URDF instance.
        self.urdf = None

        ## Filename for URDF file.
        self.urdf_filename = None

        ## URDF string.
        self.urdf_string = None
        if urdf_filename is not None:
            self.urdf_filename = urdf_filename
            with open(urdf_filename) as f:  # URDF.from_xml_file leaves the file open
                self.urdf = URDF.from_xml_string(f.read())
        if urdf_string is not None:
            self.urdf = URDF.from_xml_string(urdf_string)
        assert (
            self.urdf is not None
        ), "You need to supply a urdf, either through filename or as a string"
        self.urdf = _expand_planar(self.urdf)

        # Setup joint limits, joint position/velocity limits

        dlim = {
            0: (self.lower_actuated_joint_limits, self.upper_actuated_joint_limits),
            1: (
                -self.velocity_actuated_joint_limits,
                self.velocity_actuated_joint_limits,
            ),
        }

        # Handle potential acceleration limit
        if qddlim is not None:
            qddlim = vec(qddlim)
            if qddlim.shape[0] == 1:
                qddlim = qddlim * cs.DM.ones(self.ndof)
            assert (
                qddlim.shape[0] == self.ndof
            ), f"expected ddlim to have {self.ndof} elements"
            dlim[2] = -qddlim, qddlim

        # If user did not supply name for the model then use the one in the URDF
        if name is None:
            name = self.urdf.name

        super().__init__(name, self.ndof, time_derivs, "q", dlim, T)

    def get_urdf(self):
        return self.urdf

    def get_urdf_dirname(self):
        if self.urdf_filename is not None:
            return pathlib.Path(os.path.dirname(self.urdf_filename))
        elif self.xacro_filename is not None:
            return pathlib.Path(os.path.dirname(self.xacro_filename))

    @property
    def joint_names(self) -> List[str]:
        """! Property that gives the list of joint names.

        @return List of joint names.
        """
        return [jnt.name for jnt in self.urdf.joints]

    @property
    def link_names(self) -> List[str]:
        """! Property that gives the list of link names.

        @return List of link names.
        """
        return [lnk.name for lnk in self.urdf.links]

    @property
    def actuated_joint_names(self) -> List[str]:
        """! Property that gives the names of the actuated joints.

        @return List of actuated joint names.
        """
        return [jnt.name for jnt in self.urdf.joints if jnt.type != "fixed"]

    @property
    def ndof(self) -> int:
        """! Number of degrees of freedom.

        @return The number of degrees of freedom for the robot.
        """
        return len(self.actuated_joint_names)

    def get_joint_lower_limit(self, joint: Joint) -> float:
        """! Return the lower limit for a given joint.

        @param joint The joint instance from the URDF.
        @return The lower limit, when undefined the value -1e9 is returned.
        """
        if joint.limit is None or joint.limit.lower is None:
            return -1e9
        return joint.limit.lower

    def get_joint_upper_limit(self, joint: Joint) -> float:
        """! Return the upper limit for a given joint.

        @param joint The joint instance from the URDF.
        @return The upper limit, when undefined the value 1e9 is returned.
        """
        if joint.limit is None or joint.limit.upper is None:
            return 1e9
        return joint.limit.upper

    def get_velocity_joint_limit(self, joint: Joint) -> float:
        """! Return the velocity limit for a given joint.

        @param joint The joint instance from the URDF.
        @return The velocity limit, when undefined the value 1e9 is returned.
        """
        if joint.limit is None:
            return 1e9
        return joint.limit.velocity

    @property
    def lower_actuated_joint_limits(self) -> cs.DM:
        """! Property that defines the lower actuated joint limits.

        @return The lower joint position limits.
        """
        return cs.DM(
            [
                self.get_joint_lower_limit(jnt)
                for jnt in self.urdf.joints
                if jnt.type != "fixed"
            ]
        )

    @property
    def upper_actuated_joint_limits(self) -> cs.DM:
        """! Property that defines the upper actuated joint limits.

        @return The upper joint position limits.
        """
        return cs.DM(
            [
                self.get_joint_upper_limit(jnt)
                for jnt in self.urdf.joints
                if jnt.type != "fixed"
            ]
        )

    @property
    def velocity_actuated_joint_limits(self) -> cs.DM:
        """! Property that defines the velocity actuated joint limits.

        @return The velocity joint limits.
        """
        return cs.DM(
            [
                self.get_velocity_joint_limit(jnt)
                for jnt in self.urdf.joints
                if jnt.type != "fixed"
            ]
        )

    def add_base_frame(
        self,
        base_link: str,
        xyz: Union[None, List[float]] = None,
        rpy: Union[None, List[float]] = None,
        joint_name: str = None,
    ) -> None:
        """! Add new base frame, note this changes the root link.

        @param base_link The name for the new root link.
        @param xyz The position of the new link with respect to the current root link. Defaults to [0.0, 0.0, 0.0].
        @param rpy The orientation as Euler (RPY) angles, defined in radians, with respect to the current root link. Defaults to [0.0, 0.0, 0.0].
        @param joint_name The name for the joint that connects the current root link with the new base frame. Defaults to "{base_link}_and_{current_root_link}_joint".
        """

        parent_link = base_link
        child_link = self.urdf.get_root()  # i.e. current root

        if xyz is None:
            xyz = [0.0] * 3

        if rpy is None:
            rpy = [0.0] * 3

        if not isinstance(joint_name, str):
            joint_name = parent_link + "_and_" + child_link + "_joint"

        self.urdf.add_link(Link(name=parent_link))

        joint = Joint(
            name=joint_name,
            parent=parent_link,
            child=child_link,
            joint_type="fixed",
            origin=Pose(xyz=xyz, rpy=rpy),
        )
        self.urdf.add_joint(joint)

    def get_root_link(self) -> str:
        """! The root link name.

        @return The name of the root link.
        """
        return self.urdf.get_root()

    def get_link_visual_origin(self, link: Link) -> Tuple[cs.DM]:
        """! Get the link position and orientation for the link visual.

        @param link The link of interest.
        @return The position and orientation.
        """
        xyz, rpy = cs.DM.zeros(3), cs.DM.zeros(3)
        if link.visual is not None:
            if link.visual.origin is not None:
                origin = link.visual.origin
                xyz, rpy = cs.DM(origin.xyz), cs.DM(origin.rpy)
        return xyz, rpy

    def get_joint_origin(self, joint: Joint) -> Tuple[cs.DM]:
        """! Get the origin for the joint.

        @param The joint of interest.
        @return The position and orientation of the joint.
        """
        xyz, rpy = cs.DM.zeros(3), cs.DM.zeros(3)
        if joint.origin is not None:
            xyz, rpy = cs.DM(joint.origin.xyz), cs.DM(joint.origin.rpy)
        return xyz, rpy

    def get_joint_axis(self, joint: Joint) -> cs.DM:
        """! Get the axis of a joint.

        @param The joint of interest.
        @return The normalized joint axis."""
        axis = cs.DM(joint.axis) if joint.axis is not None else cs.DM([1.0, 0.0, 0.0])
        return unit(axis)

    def get_actuated_joint_index(self, joint_name: str) -> int:
        """! Get the joint index for a given joint name.

        @param The name of the joint.
        @return Index for the joint.
        """
        return self.actuated_joint_names.index(joint_name)

    def get_random_joint_positions(
        self,
        n: int = 1,
        xlim: Union[None, Tuple[ArrayType]] = None,
        ylim: Union[None, Tuple[ArrayType]] = None,
        zlim: Union[None, Tuple[ArrayType]] = None,
        base_link: Union[None, str] = None,
    ) -> cs.DM:
        """! Random joint positions within actuator limits and optionally within a box for a given base link.

        @param n Number of joint positions. Default is 1.
        @param xlim Limits (lower, upper) of the x position of every link in the base frame. None means there are no limits.
        @param ylim Limits (lower, upper) of the y position of every link in the base frame. None means there are no limits.
        @param zlim Limits (lower, upper) of the z position of every link in the base frame. None means there are no limits.
        @param base_link The link to define the x, y, z limits. None means the root link is used.
        @return Random joint positions with dimension ndof-by-n.
        """

        # Joints without position limits (e.g. continuous) are sampled in [-pi, pi]
        lo, hi = [], []
        for jnt in self.urdf.joints:
            if jnt.type == "fixed":
                continue
            lim = jnt.limit
            if (
                jnt.type == "continuous"
                or lim is None
                or None in (lim.lower, lim.upper)
            ):
                lo.append(-pi)
                hi.append(pi)
            else:
                lo.append(lim.lower)
                hi.append(lim.upper)

        box = [(i, lim) for i, lim in enumerate((xlim, ylim, zlim)) if lim is not None]
        pos = []
        if box:
            base_link = self.get_root_link() if base_link is None else base_link
            pos = [
                self.get_link_position_function(link, base_link)
                for link in self.link_names
            ]

        def in_box(q):
            for p in pos:
                pp = p(q).toarray().flatten()
                if any(not (lim[0] <= pp[i] <= lim[1]) for i, lim in box):
                    return False
            return True

        def randq(max_tries=10000):
            for _ in range(max_tries):
                q = cs.DM(cs.np.random.uniform(lo, hi))
                if in_box(q):
                    return q
            raise RuntimeError(
                f"no joint positions found with every link in the box after {max_tries} tries"
            )

        return cs.horzcat(*[randq() for _ in range(n)])

    def get_random_pose_in_global_link(self, link_name: str) -> cs.DM:
        """Random end-effector pose within robot limits.

        @param link_name Name of the end-effector link.
        @return Random homogeneous transformation array within robot limits defined in the global link frame.
        """
        q = self.get_random_joint_positions()
        return self.get_global_link_transform(link_name, q)

    def make_function(
        self,
        label: str,
        link: str,
        method: Callable,
        n: int = 1,
        base_link: Union[None, str] = None,
        axis: Union[None, cs.DM] = None,
        numpy_output=False,
        dq: bool = False,
    ):
        """! Automate function generation. This is an internal function for the RobotModel class and <b>SHOULD NOT</b> be used."""
        states = [cs.SX.sym("q", self.ndof)]
        if dq:
            states.append(cs.SX.sym("dq", self.ndof))
        args = [link] + states
        if axis is not None:
            args.append(axis)
        kwargs = {}
        if base_link is not None:
            kwargs["base_link"] = base_link
        out = method(*args, **kwargs)
        F = cs.Function(label, states, [out])

        class ListFunction:
            def __init__(self, F, n):
                self.F = F
                self.n = n

            @arrayify_args
            def __call__(self, *Q):
                for X in Q:
                    assert (
                        X.shape[1] == self.n
                    ), f"expected input with {self.n} columns, got {X.shape[0]}-by-{X.shape[1]}"
                return [self.F(*x) for x in zip(*map(cs.horzsplit, Q))]

            def size_in(self, i):
                return self.F.size_in(i)

            def size_out(self, i):
                return self.F.size_out(i)

            def size1_in(self, i):
                return self.F.size1_in(i)

            def size1_out(self, i):
                return self.F.size1_out(i)

            def size2_in(self, i):
                return self.F.size2_in(i)

            def size2_out(self, i):
                return self.F.size2_out(i)

            def numel_in(self):
                return self.F.numel_in()

            def numel_out(self):
                return self.F.numel_out()

        if n > 1 and out.shape[1] == 1:
            F = F.map(n)

        elif n > 1 and out.shape[1] > 1:
            F = ListFunction(F, n)

        if numpy_output:

            class NumpyOutputFunction:
                def __init__(self, F):
                    self.F = F

                    if isinstance(F, ListFunction):
                        self.call = self._call_list
                    else:
                        self.call = self._call

                @staticmethod
                def handle(fout):
                    if fout.shape[1] == 1:
                        return fout.flatten()
                    else:
                        return fout

                def _call_list(self, *Q):
                    return [self.handle(fout.toarray()) for fout in self.F(*Q)]

                def _call(self, *q):
                    return self.handle(self.F(*q).toarray())

                def __call__(self, *q):
                    assert not any(
                        isinstance(x, cs.SX) for x in q
                    ), "numpy_output=False was specified, you can not pass symbolic variables"
                    return self.call(*q)

            F = NumpyOutputFunction(F)

        return F

    @arrayify_args
    @listify_output
    def get_global_link_transform(self, link: str, q: ArrayType) -> CasADiArrayType:
        """! Get the link transform in the global frame for a given joint state q.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Homogeneous transform array.
        """

        return self._chain(link, q)[0]

    def _chain(self, link: str, q: ArrayType) -> Tuple[CasADiArrayType, List[Tuple]]:
        """! Walk the chain of joints from the root to a link once.

        @param link Name of the link.
        @param q Joint position array.
        @return The link transform in the global frame, and a list with (type, index, z, p) for each joint in the chain that moves: its type, its index in q, and its axis z and origin p in the global frame.
        """
        assert (
            link in self.urdf.link_map
        ), f"given link '{link}' does not appear in URDF"
        T, joints = I4(), []
        root = self.urdf.get_root()
        if link == root:
            return T, joints

        for joint_name in self.urdf.get_chain(root, link, links=False):
            joint = self.urdf.joint_map[joint_name]
            xyz, rpy = self.get_joint_origin(joint)
            T = T @ rt2tr(rpy2r(rpy), xyz)
            if joint.type == "fixed":
                continue

            index = self.get_actuated_joint_index(joint.name)
            axis = self.get_joint_axis(joint)
            joints.append((joint.type, index, T[:3, :3] @ axis, T[:3, 3]))

            if joint.type in {"revolute", "continuous"}:
                T = T @ r2t(angvec2r(q[index], axis))

            elif joint.type == "prismatic":
                T = T @ rt2tr(I3(), q[index] * axis)

            else:
                raise JointTypeNotSupported(joint.type)

        return T, joints

    def get_global_link_transform_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function which computes the link transform in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the transform for a given joint state. If n > 1 then a list of transform are given for each corresponding joint state.
        """
        return self.make_function(
            "T", link, self.get_global_link_transform, n=n, numpy_output=numpy_output
        )

    @arrayify_args
    @listify_output
    def get_link_transform(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the link transform in a given base frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Homogeneous transform array.
        """
        T_L_W = self.get_global_link_transform(link, q)
        T_B_W = self.get_global_link_transform(base_link, q)
        return invt(T_B_W) @ T_L_W

    def get_link_transform_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> CasADiArrayType:
        """! Get the function that computes the transform in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the transform for a given joint state. If n > 1 then a list of transform are given for each corresponding joint state.
        """
        return self.make_function(
            "T",
            link,
            self.get_link_transform,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_position(self, link: str, q: ArrayType) -> CasADiArrayType:
        """! Get the link position in the global frame for a given joint state q.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Position array.
        """
        return transl(self.get_global_link_transform(link, q))

    def get_global_link_position_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the global position of a given link.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the position for a given joint state. If n > 1 then an array is computed whose columns each correspond to the respective joint state in the input.
        """
        return self.make_function(
            "p", link, self.get_global_link_position, n=n, numpy_output=numpy_output
        )

    @arrayify_args
    @listify_output
    def get_link_position(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the link position in a given base frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Position array.
        """
        return transl(self.get_link_transform(link, q, base_link))

    def get_link_position_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the position of a link in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the position for a given joint state. If n > 1 then an array is computed whose columns each correspond to the respective joint state in the input.
        """
        return self.make_function(
            "p",
            link,
            self.get_link_position,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_rotation(self, link: str, q: ArrayType) -> CasADiArrayType:
        """! Get the link rotation in the global frame for a given joint state q.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Rotation array.
        """
        return t2r(self.get_global_link_transform(link, q))

    def get_global_link_rotation_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes a rotation matrix in the global link.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the rotation for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "R", link, self.get_global_link_rotation, n=n, numpy_output=numpy_output
        )

    @arrayify_args
    @listify_output
    def get_link_rotation(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the rotation matrix for a link in a given base frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Rotation array.
        """
        return t2r(self.get_link_transform(link, q, base_link))

    def get_link_rotation_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the rotation matrix for a link in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the rotation for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "R",
            link,
            self.get_link_rotation,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_quaternion(self, link: str, q: ArrayType) -> CasADiArrayType:
        """! Get a quaternion in the global frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Quaternion array.
        """

        # Setup
        assert link in self.urdf.link_map.keys(), "given link does not appear in URDF"
        root = self.urdf.get_root()
        quat = Quaternion(0.0, 0.0, 0.0, 1.0)
        if link == root:
            return quat.getquat()

        # Iterate over joints in chain
        for joint_name in self.urdf.get_chain(root, link, links=False):
            joint = self.urdf.joint_map[joint_name]
            xyz, rpy = self.get_joint_origin(joint)

            if joint.type == "fixed":
                quat = Quaternion.fromrpy(rpy) * quat
                continue

            joint_index = self.get_actuated_joint_index(joint.name)
            qi = q[joint_index]

            quat = Quaternion.fromrpy(rpy) * quat
            if joint.type in {"revolute", "continuous"}:
                quat = Quaternion.fromangvec(qi, self.get_joint_axis(joint)) * quat

            elif joint.type == "prismatic":
                pass

            else:
                raise JointTypeNotSupported(joint.type)

        return quat.getquat()

    def get_global_link_quaternion_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes a quaternion in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the quaternion for a given joint state. If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        return self.make_function(
            "quat",
            link,
            self.get_global_link_quaternion,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_quaternion(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the quaternion defined in a given base frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Quaternion array.
        """
        quat_L_W = Quaternion.fromvec(self.get_global_link_quaternion(link, q))
        quat_B_W = Quaternion.fromvec(self.get_global_link_quaternion(base_link, q))
        return (quat_L_W * quat_B_W.inv()).getquat()

    def get_link_quaternion_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes a quaternion defined in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the quaternion for a given joint state. If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        return self.make_function(
            "quat",
            link,
            self.get_link_quaternion,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_rpy(self, link: str, q: ArrayType) -> CasADiArrayType:
        """! Get the Roll-Pitch-Yaw angles in the global frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return RPY euler angles in radians.
        """
        return Quaternion.fromvec(self.get_global_link_quaternion(link, q)).getrpy()

    def get_global_link_rpy_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ):
        """! Get the function that computes the Roll-Pitch-Yaw angles in the global frame."""
        return self.make_function(
            "quat", link, self.get_global_link_rpy, n=n, numpy_output=numpy_output
        )

    @arrayify_args
    @listify_output
    def get_link_rpy(self, link: str, q: ArrayType, base_link: str) -> CasADiArrayType:
        """! Get the the Roll-Pitch-Yaw angles defined in a given base frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return RPY euler angles in radians.
        """
        return Quaternion.fromvec(self.get_link_quaternion(link, q, base_link)).getrpy()

    def get_link_rpy_function(
        self, link: str, base_link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the Roll-Pitch-Yaw angles defined in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the RPY angles for a given joint state. If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        return self.make_function(
            "rpy",
            link,
            self.get_link_rpy,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_geometric_jacobian(
        self, link: str, q: ArrayType
    ) -> CasADiArrayType:
        """! Compute the geometric Jacobian matrix in the global frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Geometric Jacobian.
        """

        return self._global_jacobian(link, q)[1]

    def _global_jacobian(self, link: str, q: ArrayType) -> Tuple[CasADiArrayType]:
        """! The global link transform, geometric Jacobian, and the indices in q of the joints from the root to the link, from one walk along the chain."""
        T, joints = self._chain(link, q)
        e = T[:3, 3]
        columns = [cs.DM.zeros(6)] * self.ndof  # zero for joints outside the chain
        for joint_type, index, z, p in joints:
            if joint_type == "prismatic":
                columns[index] = cs.vertcat(z, cs.DM.zeros(3))
            else:
                columns[index] = cs.vertcat(cs.cross(z, e - p), z)
        return T, cs.horzcat(*columns), [index for _, index, _, _ in joints]

    @staticmethod
    def _global_jacobian_dot(J: CasADiArrayType, chain: List[int], dq: ArrayType):
        """! Time derivative of a global geometric Jacobian J for the joint velocity dq.

        Column i is [w x Jv_i + Jw_i x v; w x Jw_i], with w the angular velocity of the
        frame before joint i and v the velocity of the link origin due to joint i and the
        joints after it (Jw_i = 0 for a prismatic joint). It is linear in dq: with dq the
        k-th unit vector it is dJ/dq_k.

        @param J Global geometric Jacobian of the link.
        @param chain Indices in q of the joints from the root to the link.
        @param dq Joint velocity array.
        @return Time derivative of J.
        """
        columns = [cs.DM.zeros(6)] * J.shape[1]
        w, v = cs.DM.zeros(3), J[:3, :] @ dq
        for i in chain:
            Jv, Jw = J[:3, i], J[3:, i]
            columns[i] = cs.vertcat(cs.cross(w, Jv) + cs.cross(Jw, v), cs.cross(w, Jw))
            w, v = w + Jw * dq[i], v - Jv * dq[i]
        return cs.horzcat(*columns)

    def get_global_link_geometric_jacobian_function(
        self,
        link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the geometric jacobian in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the geometric jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "J",
            link,
            self.get_global_link_geometric_jacobian,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_analytical_jacobian(
        self, link: str, q: ArrayType
    ) -> CasADiArrayType:
        """! Compute the analytical Jacobian matrix in the global frame.

        The derivative of [position; roll, pitch, yaw] of the link with respect to q.
        The angular rows are the derivative of the roll-pitch-yaw angles from
        get_global_link_rpy (R = Rz(yaw) Ry(pitch) Rx(roll), about fixed axes), which is singular
        at a pitch of +-90 degrees.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Analytic Jacobian.
        """
        return cs.vertcat(
            self.get_global_link_linear_jacobian(link, q),
            self.get_global_link_angular_analytical_jacobian(link, q),
        )

    def get_global_link_analytical_jacobian_function(
        self,
        link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the analytical jacobian in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the analytic jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "J_a",
            link,
            self.get_global_link_analytical_jacobian,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_geometric_jacobian(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the geometric jacobian of a link relative to a base link.

        Maps the joint velocities to the motion of the link relative to the base link,
        in the base frame: the velocity of the link origin, d(p_rel)/dt with p_rel the
        position from get_link_position, and the angular velocity relative to the base.
        Both links may move with q (e.g. one hand relative to the other, or an arm
        relative to a mobile base); when the base does not, this is the global Jacobian
        rotated into the base frame. The link's motion in the world written in the base
        frame is instead blkdiag(R_B^T, R_B^T) @ get_global_link_geometric_jacobian(link, q),
        with R_B = get_global_link_rotation(base_link, q).

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Geometric Jacobian.
        """
        TL, JL, _ = self._global_jacobian(link, q)
        TB, JB, _ = self._global_jacobian(base_link, q)
        R = TB[:3, :3].T
        r = TL[:3, 3] - TB[:3, 3]
        Jv = JL[:3, :] - JB[:3, :] + skew(r) @ JB[3:, :]  # v_L - v_B - w_B x r
        Jw = JL[3:, :] - JB[3:, :]
        return cs.vertcat(R @ Jv, R @ Jw)

    def get_link_geometric_jacobian_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """Get the function that computes the geometric jacobian in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the geometric jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "J",
            link,
            self.get_link_geometric_jacobian,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_analytical_jacobian(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Compute the analytical Jacobian matrix relative to a base link.

        The derivative of [position; roll, pitch, yaw] of the link relative to the base link
        with respect to q (the linear rows are those of get_link_geometric_jacobian).
        The angular rows are the derivative of the roll-pitch-yaw angles from
        get_link_rpy (R = Rz(yaw) Ry(pitch) Rx(roll), about fixed axes), which is singular
        at a pitch of +-90 degrees.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Analytic Jacobian.
        """
        return cs.vertcat(
            self.get_link_linear_jacobian(link, q, base_link),
            self.get_link_angular_analytical_jacobian(link, q, base_link),
        )

    def get_link_analytical_jacobian_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the analytical jacobian in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the analytic jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "J_a",
            link,
            self.get_link_analytical_jacobian,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_linear_jacobian(
        self, link: str, q: ArrayType
    ) -> CasADiArrayType:
        """! Compute the linear part of the geometric jacobian in the global frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Linear part of the Jacobian.
        """
        J = self.get_global_link_geometric_jacobian(link, q)
        return J[:3, :]

    def get_global_link_linear_jacobian_function(
        self,
        link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the linear part of the geometric jacobian in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the linear part of the Jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "Jl",
            link,
            self.get_global_link_linear_jacobian,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_linear_jacobian(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the linear part of the geometric jacobian relative to a base link, d(p_rel)/dq.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Linear part of the Jacobian.
        """
        J = self.get_link_geometric_jacobian(link, q, base_link)
        return J[:3, :]

    def get_link_linear_jacobian_function(
        self, link: str, base_link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the linear part of the geometric jacobian in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the linear part of the Jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "Jl",
            link,
            self.get_link_linear_jacobian,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_angular_geometric_jacobian(
        self, link: str, q: ArrayType
    ) -> CasADiArrayType:
        """! Compute the angular part of the geometric jacobian in the global frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Angular part of the geometric Jacobian.
        """
        J = self.get_global_link_geometric_jacobian(link, q)
        return J[3:, :]

    def get_global_link_angular_geometric_jacobian_function(
        self,
        link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the angular part of the geometric jacobian in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the angular part of the geometric Jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "Ja",
            link,
            self.get_global_link_angular_geometric_jacobian,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_angular_analytical_jacobian(
        self, link: str, q: ArrayType
    ) -> CasADiArrayType:
        """! Compute the angular part of the analytical Jacobian matrix in the global frame.

        The angular rows are the derivative of the roll-pitch-yaw angles from
        get_global_link_rpy (R = Rz(yaw) Ry(pitch) Rx(roll), about fixed axes), which is singular
        at a pitch of +-90 degrees.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @return Angular part of the analytical Jacobian.
        """
        return self.get_link_angular_analytical_jacobian(link, q, self.get_root_link())

    def get_global_link_angular_analytical_jacobian_function(
        self,
        link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the angular part of the analytical jacobian in the global frame.

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the angular part of the geometric Jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "Ja",
            link,
            self.get_global_link_angular_analytical_jacobian,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_angular_geometric_jacobian(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Get the angular part of the geometric jacobian relative to a base link.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Angular part of the geometric Jacobian.
        """
        J = self.get_link_geometric_jacobian(link, q, base_link)
        return J[3:, :]

    def get_link_angular_geometric_jacobian_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the angular part of the geometric jacobian in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the angular part of the geometric Jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "Ja",
            link,
            self.get_link_angular_geometric_jacobian,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_angular_analytical_jacobian(
        self, link: str, q: ArrayType, base_link: str
    ) -> CasADiArrayType:
        """! Compute the angular part of the analytical Jacobian matrix relative to a base link.

        The angular rows are the derivative of the roll-pitch-yaw angles from
        get_link_rpy (R = Rz(yaw) Ry(pitch) Rx(roll), about fixed axes), which is singular
        at a pitch of +-90 degrees.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @return Angular part of the analytical Jacobian.
        """

        # Compute rpy derivative Ja
        q_sym = cs.SX.sym("q_sym", self.ndof)
        rpy = self.get_link_rpy(link, q_sym, base_link)
        Ja = cs.jacobian(rpy, q_sym)

        # Functionize Ja
        Ja = cs.Function("Ja", [q_sym], [Ja])

        return Ja(q)

    def get_link_angular_analytical_jacobian_function(
        self,
        link: str,
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the angular part of the analytical jacobian in a given base frame.

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the angular part of the analytical Jacobian for a given joint state. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        return self.make_function(
            "Ja",
            link,
            self.get_link_angular_analytical_jacobian,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_log(
        self, link: str, q: ArrayType, R_target: Optional[ArrayType] = None
    ) -> CasADiArrayType:
        """! Logarithm map of the link orientation in the global frame, e = log3(R_target^T R).

        With R_target, e is the orientation error of the link (e.g. an end-effector)
        from the target: zero at the target, with |e| the angle to it. Unlike roll-pitch-
        yaw, it is singular only at an error of pi, so it suits orientation tracking, e.g.
        a cost |e|^2 or, in a differential-IK QP, e + J_e dq dt = 0 with J_e from
        get_global_link_log_jacobian.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param R_target Target rotation matrix (3-by-3) in the global frame. Default is the identity.
        @return Rotation vector e (3-by-1).
        """
        R = self.get_global_link_rotation(link, q)
        return log3(R if R_target is None else R_target.T @ R)

    def get_global_link_log_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the logarithm map of the link orientation in the global frame (without a target).

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the rotation vector for a given joint state.
        """
        return self.make_function(
            "log", link, self.get_global_link_log, n=n, numpy_output=numpy_output
        )

    @arrayify_args
    @listify_output
    def get_global_link_log_jacobian(
        self, link: str, q: ArrayType, R_target: Optional[ArrayType] = None
    ) -> CasADiArrayType:
        """! Jacobian of get_global_link_log with respect to q, jlog3(e) @ R^T @ J_w.

        J_w is the angular part of the geometric Jacobian, so R^T J_w dq is the angular
        velocity in the link frame. With R_target, it is the Jacobian of the orientation
        error used for orientation tracking.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param R_target Target rotation matrix (3-by-3) in the global frame. Default is the identity.
        @return Jacobian (3-by-ndof).
        """
        T, J, _ = self._global_jacobian(link, q)
        R = T[:3, :3]
        e = log3(R if R_target is None else R_target.T @ R)
        return jlog3(e) @ R.T @ J[3:, :]

    def get_global_link_log_jacobian_function(
        self, link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the Jacobian of the logarithm map of the link orientation in the global frame (without a target).

        @param link Name of the end-effector link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the Jacobian for a given joint state.
        """
        return self.make_function(
            "J_log",
            link,
            self.get_global_link_log_jacobian,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_log(
        self,
        link: str,
        q: ArrayType,
        base_link: str,
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Logarithm map of the link orientation relative to a base link, e = log3(R_target^T R_rel).

        With R_target, e is the orientation error of the link (e.g. an end-effector)
        from the target: zero at the target, with |e| the angle to it. Unlike roll-pitch-
        yaw, it is singular only at an error of pi, so it suits orientation tracking, e.g.
        a cost |e|^2 or, in a differential-IK QP, e + J_e dq dt = 0 with J_e from
        get_link_log_jacobian.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @param R_target Target rotation matrix (3-by-3) in the base frame. Default is the identity.
        @return Rotation vector e (3-by-1).
        """
        R = self.get_link_rotation(link, q, base_link)
        return log3(R if R_target is None else R_target.T @ R)

    def get_link_log_function(
        self, link: str, base_link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the logarithm map of the link orientation relative to a base link (without a target).

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the rotation vector for a given joint state.
        """
        return self.make_function(
            "log",
            link,
            self.get_link_log,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_link_log_jacobian(
        self,
        link: str,
        q: ArrayType,
        base_link: str,
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Jacobian of get_link_log with respect to q, jlog3(e) @ R_rel^T @ J_w.

        J_w is the angular part of get_link_geometric_jacobian (relative to the base link).

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @param R_target Target rotation matrix (3-by-3) in the base frame. Default is the identity.
        @return Jacobian (3-by-ndof).
        """
        R = self.get_link_rotation(link, q, base_link)
        e = log3(R if R_target is None else R_target.T @ R)
        J = self.get_link_geometric_jacobian(link, q, base_link)
        return jlog3(e) @ R.T @ J[3:, :]

    def get_link_log_jacobian_function(
        self, link: str, base_link: str, n: int = 1, numpy_output: bool = False
    ) -> cs.Function:
        """! Get the function that computes the Jacobian of the logarithm map of the link orientation relative to a base link (without a target).

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the Jacobian for a given joint state.
        """
        return self.make_function(
            "J_log",
            link,
            self.get_link_log_jacobian,
            base_link=base_link,
            n=n,
            numpy_output=numpy_output,
        )

    JACOBIAN_KINDS = (
        "geometric",
        "analytical",
        "linear",
        "angular_geometric",
        "angular_analytical",
        "log",
    )

    def _kind_jacobian(self, prefix: str, kind: str, R_target: Optional[ArrayType]):
        """! The method <prefix>_<kind>_jacobian and the extra arguments it takes."""
        assert kind in self.JACOBIAN_KINDS, f"kind must be one of {self.JACOBIAN_KINDS}"
        assert R_target is None or kind == "log", 'R_target is for the "log" kind'
        args = () if R_target is None else (R_target,)
        return getattr(self, f"{prefix}_{kind}_jacobian"), args

    def get_global_link_jacobian(
        self,
        link: str,
        q: ArrayType,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Jacobian of a link in the global frame, of the given kind.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param kind One of JACOBIAN_KINDS, the Jacobian of get_global_link_<kind>_jacobian: "geometric" (default, [linear; angular velocity]), "analytical" ([linear; roll-pitch-yaw rates]), "linear", "angular_geometric", "angular_analytical" or "log".
        @param R_target Target rotation matrix of the "log" kind, see get_global_link_log.
        @return Jacobian (6-by-ndof for geometric and analytical, 3-by-ndof otherwise).
        """
        method, args = self._kind_jacobian("get_global_link", kind, R_target)
        return method(link, q, *args)

    def get_global_link_jacobian_function(
        self,
        link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes a Jacobian in the global frame (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param kind Jacobian kind, see get_global_link_jacobian.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of q. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        method = functools.partial(self.get_global_link_jacobian, kind=kind)
        return self.make_function("J", link, method, n=n, numpy_output=numpy_output)

    def get_link_jacobian(
        self,
        link: str,
        q: ArrayType,
        base_link: str,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Jacobian of a link relative to a base link, of the given kind.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian (the Jacobian of get_link_<kind>_jacobian).
        @param R_target Target rotation matrix of the "log" kind, see get_link_log.
        @return Jacobian (6-by-ndof for geometric and analytical, 3-by-ndof otherwise).
        """
        method, args = self._kind_jacobian("get_link", kind, R_target)
        return method(link, q, base_link, *args)

    def get_link_jacobian_function(
        self,
        link: str,
        base_link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes a Jacobian relative to a base link (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of q. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        method = functools.partial(self.get_link_jacobian, kind=kind)
        return self.make_function(
            "J", link, method, n=n, base_link=base_link, numpy_output=numpy_output
        )

    def _jacobian_dot(
        self,
        link: str,
        q: ArrayType,
        base_link: Optional[str],
        kind: str,
        R_target: Optional[ArrayType],
        times_dq: bool,
    ) -> Callable:
        """! Time derivative of a Jacobian, as a function of the joint velocity dq.

        Everything that depends only on q is computed once, so the returned function can
        be called for several dq (e.g. the unit vectors, for dJ/dq). It returns dJ/dt, or
        dJ/dt @ dq when times_dq is true: then each matrix is multiplied by dq before
        the products, which is cheaper than forming dJ/dt.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link, or None for the global frame.
        @param kind One of JACOBIAN_KINDS: the Jacobian of get_*_link_<kind>_jacobian.
        @param R_target Target rotation matrix of the log kind, see get_*_link_log.
        @param times_dq When true, the function returns dJ/dt @ dq.
        @return Function of dq.
        """
        assert kind in self.JACOBIAN_KINDS, f"kind must be one of {self.JACOBIAN_KINDS}"
        # The geometric Jacobian J of the link (relative to the base link if given) and
        # the rotation R of the link in that frame; and the parts of the derivative that
        # depend only on q
        TL, JL, chain_L = self._global_jacobian(link, q)
        R, J = TL[:3, :3], JL
        if base_link is not None:
            TB, JB, chain_B = self._global_jacobian(base_link, q)
            RB, r = TB[:3, :3].T, TL[:3, 3] - TB[:3, 3]
            A = JL[:3, :] - JB[:3, :] + skew(r) @ JB[3:, :]
            W = JL[3:, :] - JB[3:, :]
            R, J = RB @ R, cs.vertcat(RB @ A, RB @ W)
        if kind.endswith("analytical"):  # Ja = E Jw, with d(rpy)/dt = E w
            rpy = self.get_link_rpy(link, q, base_link or self.get_root_link())
            E, dE_drpy = rpy_rate_matrix(rpy), vec_jacobian(rpy_rate_matrix, rpy)
        elif kind == "log":  # J_log = jlog3(e) R^T Jw, with de/dt = J_log dq
            e = log3(R if R_target is None else R_target.T @ R)
            M, dM_de, RJw = jlog3(e) @ R.T, vec_jacobian(jlog3, e), R.T @ J[3:, :]

        def jacobian_dot(dq):
            P = (lambda X: X @ dq) if times_dq else (lambda X: X)
            w = J[3:, :] @ dq  # angular velocity of the link (in the base frame)
            dJ = P(self._global_jacobian_dot(JL, chain_L, dq))
            if base_link is not None:  # product rule, d(R_B^T)/dt = -R_B^T skew(w_B)
                dJB = P(self._global_jacobian_dot(JB, chain_B, dq))
                wB, dr = JB[3:, :] @ dq, (JL[:3, :] - JB[:3, :]) @ dq
                dA = dJ[:3, :] - dJB[:3, :] + skew(dr) @ P(JB[3:, :])
                dA += skew(r) @ dJB[3:, :] - skew(wB) @ P(A)
                dW = dJ[3:, :] - dJB[3:, :] - skew(wB) @ P(W)
                dJ = cs.vertcat(RB @ dA, RB @ dW)

            if kind == "geometric":
                return dJ
            if kind == "linear":
                return dJ[:3, :]
            if kind == "angular_geometric":
                return dJ[3:, :]
            if kind == "log":
                dRJw = dJ[3:, :] - skew(w) @ P(J[3:, :])  # R d(R^T Jw)/dt
                return cs.reshape(dM_de @ (M @ w), 3, 3) @ P(RJw) + M @ dRJw
            dE = cs.reshape(dE_drpy @ (E @ w), 3, 3)
            dJa = dE @ P(J[3:, :]) + E @ dJ[3:, :]
            return dJa if kind == "angular_analytical" else cs.vertcat(dJ[:3, :], dJa)

        return jacobian_dot

    def _jacobian_hessian(self, link, q, base_link, kind, R_target):
        """! dJ/dq as [dJ/dq_0, ..., dJ/dq_(ndof-1)], from _jacobian_dot with dq the unit vectors."""
        jacobian_dot = self._jacobian_dot(link, q, base_link, kind, R_target, False)
        I = cs.DM.eye(self.ndof)
        return cs.horzcat(*[jacobian_dot(I[:, k]) for k in range(self.ndof)])

    @arrayify_args
    @listify_output(n_states=2)
    def get_global_link_jacobian_dot(
        self,
        link: str,
        q: ArrayType,
        dq: ArrayType,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Time derivative dJ/dt of a Jacobian in the global frame.

        Used in acceleration-level tasks, where the task acceleration is
        J ddq + dJ/dt dq. When only dJ/dt dq is needed, get_global_link_jacobian_dot_times_dq
        is cheaper.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param dq Joint velocity array.
        @param kind Jacobian of get_global_link_<kind>_jacobian, one of JACOBIAN_KINDS: "geometric" (default), "analytical", "linear", "angular_geometric", "angular_analytical" or "log".
        @param R_target Target rotation matrix of the "log" kind, see get_global_link_log.
        @return Array of the shape of the Jacobian.
        """
        return self._jacobian_dot(link, q, None, kind, R_target, False)(dq)

    def get_global_link_jacobian_dot_function(
        self,
        link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the time derivative of a Jacobian in the global frame (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of (q, dq). If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        method = functools.partial(self.get_global_link_jacobian_dot, kind=kind)
        return self.make_function(
            "dJ", link, method, n=n, numpy_output=numpy_output, dq=True
        )

    @arrayify_args
    @listify_output(n_states=2)
    def get_global_link_jacobian_dot_times_dq(
        self,
        link: str,
        q: ArrayType,
        dq: ArrayType,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! The product dJ/dt dq for a Jacobian in the global frame, computed without forming dJ/dt.

        The task acceleration at zero joint acceleration, e.g. for the geometric kind the
        linear and angular acceleration of the link [d^2p/dt^2; dw/dt] when ddq = 0.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param dq Joint velocity array.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param R_target Target rotation matrix of the "log" kind, see get_global_link_log.
        @return Vector with as many rows as the Jacobian.
        """
        return self._jacobian_dot(link, q, None, kind, R_target, True)(dq)

    def get_global_link_jacobian_dot_times_dq_function(
        self,
        link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes dJ/dt dq for a Jacobian in the global frame (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of (q, dq). If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        method = functools.partial(
            self.get_global_link_jacobian_dot_times_dq, kind=kind
        )
        return self.make_function(
            "dJdq", link, method, n=n, numpy_output=numpy_output, dq=True
        )

    @arrayify_args
    @listify_output
    def get_global_link_jacobian_hessian(
        self,
        link: str,
        q: ArrayType,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Derivative of a Jacobian in the global frame with respect to q, [dJ/dq_0, ..., dJ/dq_(ndof-1)].

        Block k (columns k*ndof to (k+1)*ndof) is dJ/dq_k, and dJ/dt = sum_k dJ/dq_k dq_k.
        Used e.g. for the gradient of manipulability or exact second derivatives in
        optimisation.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param R_target Target rotation matrix of the "log" kind, see get_global_link_log.
        @return Array with the rows of the Jacobian and ndof^2 columns.
        """
        return self._jacobian_hessian(link, q, None, kind, R_target)

    def get_global_link_jacobian_hessian_function(
        self,
        link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes dJ/dq for a Jacobian in the global frame (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of q. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        method = functools.partial(self.get_global_link_jacobian_hessian, kind=kind)
        return self.make_function("H", link, method, n=n, numpy_output=numpy_output)

    @arrayify_args
    @listify_output(n_states=2)
    def get_link_jacobian_dot(
        self,
        link: str,
        q: ArrayType,
        dq: ArrayType,
        base_link: str,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Time derivative dJ/dt of a Jacobian relative to a base link.

        See get_global_link_jacobian_dot; the Jacobian is that of get_link_<kind>_jacobian.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param dq Joint velocity array.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param R_target Target rotation matrix of the "log" kind, see get_link_log.
        @return Array of the shape of the Jacobian.
        """
        return self._jacobian_dot(link, q, base_link, kind, R_target, False)(dq)

    def get_link_jacobian_dot_function(
        self,
        link: str,
        base_link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes the time derivative of a Jacobian relative to a base link (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of (q, dq). If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        method = functools.partial(self.get_link_jacobian_dot, kind=kind)
        return self.make_function(
            "dJ",
            link,
            method,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
            dq=True,
        )

    @arrayify_args
    @listify_output(n_states=2)
    def get_link_jacobian_dot_times_dq(
        self,
        link: str,
        q: ArrayType,
        dq: ArrayType,
        base_link: str,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! The product dJ/dt dq for a Jacobian relative to a base link, computed without forming dJ/dt.

        See get_global_link_jacobian_dot_times_dq.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param dq Joint velocity array.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param R_target Target rotation matrix of the "log" kind, see get_link_log.
        @return Vector with as many rows as the Jacobian.
        """
        return self._jacobian_dot(link, q, base_link, kind, R_target, True)(dq)

    def get_link_jacobian_dot_times_dq_function(
        self,
        link: str,
        base_link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes dJ/dt dq for a Jacobian relative to a base link (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of (q, dq). If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        method = functools.partial(self.get_link_jacobian_dot_times_dq, kind=kind)
        return self.make_function(
            "dJdq",
            link,
            method,
            n=n,
            base_link=base_link,
            numpy_output=numpy_output,
            dq=True,
        )

    @arrayify_args
    @listify_output
    def get_link_jacobian_hessian(
        self,
        link: str,
        q: ArrayType,
        base_link: str,
        kind: str = "geometric",
        R_target: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Derivative of a Jacobian relative to a base link with respect to q, [dJ/dq_0, ..., dJ/dq_(ndof-1)].

        See get_global_link_jacobian_hessian.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param R_target Target rotation matrix of the "log" kind, see get_link_log.
        @return Array with the rows of the Jacobian and ndof^2 columns.
        """
        return self._jacobian_hessian(link, q, base_link, kind, R_target)

    def get_link_jacobian_hessian_function(
        self,
        link: str,
        base_link: str,
        kind: str = "geometric",
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get the function that computes dJ/dq for a Jacobian relative to a base link (without a target for the "log" kind).

        @param link Name of the end-effector link.
        @param base_link Name of the base frame link.
        @param kind Jacobian kind, see get_global_link_jacobian_dot.
        @param n Number of joint states to expect when the function is called. Default is 1.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function of q. If n > 1 then a list of arrays are computed whose corresponding to the respective joint state in the input.
        """
        method = functools.partial(self.get_link_jacobian_hessian, kind=kind)
        return self.make_function(
            "H", link, method, n=n, base_link=base_link, numpy_output=numpy_output
        )

    @arrayify_args
    @listify_output
    def get_link_axis(
        self, link: str, q: ArrayType, axis: Union[str, ArrayType], base_link: str
    ) -> CasADiArrayType:
        """! Compute the link axis, this is a direction vector defined in the end-effector frame (e.g. the x/y/z link axis).

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param axis The axis (direction vector) defined in the end-effector frame. If 'x', 'y', 'z' is passed then the corresponding sub-array of the homogenous transform is used.
        @param base_link Name of the base frame link.
        @return Axis defined in the end-effector frame as function of the joint angles.
        """
        Tf = self.get_link_transform(link, q, base_link)

        axis2index = {"x": 0, "y": 1, "z": 2}
        if isinstance(axis, str):
            assert axis in axis2index, "axis must be either 'x', 'y', 'z' or a 3-array"
            index = axis2index[axis]
            vector = Tf[:3, index]

        elif isinstance(axis, (cs.DM, cs.SX)):
            a = axis / cs.norm_fro(axis)  # normalize

            x = Tf[:3, 0]
            y = Tf[:3, 1]
            z = Tf[:3, 2]

            vector = a[0] * x + a[1] * y + a[2] * z

        else:
            raise ValueError(f"did not recognize input for axis: {axis}")

        return vector

    def get_link_axis_function(
        self,
        link: str,
        axis: Union[str, ArrayType],
        base_link: str,
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get function for computing the link axis.

        @param link Name of the end-effector link.
        @param axis The axis (direction vector) defined in the end-effector frame. If 'x', 'y', 'z' is passed then the corresponding sub-array of the homogenous transform is used.
        @param base_link Name of the base frame link.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the link axis for a given joint state. If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        return self.make_function(
            "a",
            link,
            self.get_link_axis,
            n=n,
            base_link=base_link,
            axis=axis,
            numpy_output=numpy_output,
        )

    @arrayify_args
    @listify_output
    def get_global_link_axis(
        self, link: str, q: ArrayType, axis: Union[str, ArrayType]
    ) -> CasADiArrayType:
        """! Compute the link axis, this is a direction vector defined in the end-effector frame (e.g. the x/y/z link axis) in the global frame.

        @param link Name of the end-effector link.
        @param q Joint position array.
        @param axis The axis (direction vector) defined in the end-effector frame. If 'x', 'y', 'z' is passed then the corresponding sub-array of the homogenous transform is used.
        @return Axis defined in the end-effector frame as function of the joint angles.
        """
        return self.get_link_axis(link, q, axis, self.get_root_link())

    def get_global_link_axis_function(
        self,
        link: str,
        axis: Union[str, ArrayType],
        n: int = 1,
        numpy_output: bool = False,
    ) -> cs.Function:
        """! Get function for computing the link axis in the global frame.

        @param link Name of the end-effector link.
        @param axis The axis (direction vector) defined in the end-effector frame. If 'x', 'y', 'z' is passed then the corresponding sub-array of the homogenous transform is used.
        @param numpy_output When true, the output will be a NumPy array.
        @return A CasADi function that computes the link axis for a given joint state. If n > 1 then an array is computed whose columns correspond to the respective joint state in the input.
        """
        get_global_link_axis = functools.partial(self.get_global_link_axis, axis=axis)
        return self.make_function(
            "a", link, get_global_link_axis, n=n, numpy_output=numpy_output
        )

    @arrayify_args
    def rnea(
        self,
        q: ArrayType,
        qd: ArrayType,
        qdd: ArrayType,
        gravity: Optional[ArrayType] = None,
    ) -> CasADiArrayType:
        """! Compute the joint torques (or forces, for prismatic joints) with the recursive Newton-Euler algorithm.

        The root link is fixed; every other link may branch. Links without inertial have no mass.

        @param q Joint position.
        @param qd Joint velocity.
        @param qdd Joint acceleration.
        @param gravity Gravity acceleration in the root frame. Default is [0, 0, -9.81].
        @return Torque or force of each actuated joint.
        """
        root = self.urdf.get_root()
        children = {}  # link -> joints whose parent is that link
        for joint in self.urdf.joints:
            children.setdefault(joint.parent, []).append(joint)

        # Forward: velocities and accelerations of each link, in its own frame, from the root out
        g = cs.DM([0.0, 0.0, -9.81]) if gravity is None else cs.vec(gravity)
        w, wd, vd = {root: cs.DM.zeros(3)}, {root: cs.DM.zeros(3)}, {root: -g}
        # (joint, R, p, a, i) from the root out: the child's rotation and position in the
        # parent frame, the joint axis, and its index in q
        order, stack = [], [root]
        while stack:
            parent = stack.pop()
            for joint in children.get(parent, []):
                child = joint.child
                xyz, rpy = self.get_joint_origin(joint)
                R, p, a, i = rpy2r(rpy), xyz, self.get_joint_axis(joint), None
                if joint.type != "fixed":
                    i = self.get_actuated_joint_index(joint.name)
                if joint.type in {"revolute", "continuous"}:
                    R = R @ angvec2r(q[i], a)
                elif joint.type == "prismatic":
                    p = p + R @ (a * q[i])
                elif joint.type != "fixed":
                    raise JointTypeNotSupported(joint.type)

                R_T = R.T  # parent frame to child frame
                wp, wdp = w[parent], wd[parent]
                w[child], wd[child] = R_T @ wp, R_T @ wdp
                vd[child] = R_T @ (
                    vd[parent] + cs.cross(wdp, p) + cs.cross(wp, cs.cross(wp, p))
                )
                if joint.type in {"revolute", "continuous"}:
                    wd[child] += cs.cross(w[child], a * qd[i]) + a * qdd[i]
                    w[child] += a * qd[i]
                elif joint.type == "prismatic":
                    vd[child] += 2 * cs.cross(w[child], a * qd[i]) + a * qdd[i]
                order.append((joint, R, p, a, i))
                stack.append(child)

        # Backward: force and moment on each link, from the tips in
        f = {link: cs.DM.zeros(3) for link in self.urdf.link_map}
        n = {link: cs.DM.zeros(3) for link in self.urdf.link_map}
        tau = [None] * self.ndof
        for joint, R, p, a, i in reversed(order):
            link = self.urdf.link_map[joint.child]
            if link.inertial is not None:
                m = link.inertial.mass
                c, I = cs.DM.zeros(3), cs.DM(link.inertial.inertia.to_matrix())
                if link.inertial.origin is not None:
                    c = cs.DM(link.inertial.origin.xyz)
                    Ri = rpy2r(link.inertial.origin.rpy)
                    I = Ri @ I @ Ri.T
                c_dd = (
                    vd[link.name]
                    + cs.cross(wd[link.name], c)
                    + cs.cross(w[link.name], cs.cross(w[link.name], c))
                )
                F = m * c_dd
                f[link.name] += F
                n[link.name] += (
                    I @ wd[link.name]
                    + cs.cross(w[link.name], I @ w[link.name])
                    + cs.cross(c, F)
                )

            # pass the force and moment on to the parent link
            f_parent = R @ f[link.name]
            f[joint.parent] += f_parent
            n[joint.parent] += R @ n[link.name] + cs.cross(p, f_parent)

            if joint.type != "fixed":
                tau[i] = cs.dot(
                    n[link.name] if joint.type != "prismatic" else f[link.name], a
                )

        return cs.vertcat(*tau)
