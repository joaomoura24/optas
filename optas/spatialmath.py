"""! @brief This is a partial port to Python/CasADi, with some modifications and additions, of the Spatial Math Toolbox for MATLAB. See the following. https://github.com/petercorke/spatialmath-matlab"""

import functools
import inspect
import casadi as cs
import numpy as np
from casadi import sin, cos, vec
from typing import List, Dict, Tuple, Union, Callable, Sequence, TypeVar

_R = TypeVar("_R")

## Accepted array types.
ArrayType = Union[cs.DM, cs.SX, List[float], Tuple[float, ...], np.ndarray, float, int]

## CasADi array types typically returned by OpTaS methods.
CasADiArrayType = Union[cs.DM, cs.SX]

## The number pi (i.e. 3.141...).
pi = np.pi

## The machine epsilon.
eps = np.finfo(float).eps


def arrayify_args(fun: Callable[..., _R]) -> Callable[..., _R]:
    """! Decorator that ensures all input arguments are casadi arrays (i.e. either DM or SX).

    @param fun Callable function
    @return Wrapper that ensures the input to the given function are casadi arrays.
    """

    _arraylike_types = (cs.DM, cs.SX, list, tuple, np.ndarray, float, int)
    params = inspect.signature(fun).parameters
    positional = [
        name
        for name, p in params.items()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    array_defaults = {
        name: p.default
        for name, p in params.items()
        if isinstance(p.default, _arraylike_types)
    }

    def handle(a):
        return cs.horzcat(a) if isinstance(a, _arraylike_types) else a

    @functools.wraps(fun)
    def wrap(*args, **kwargs):
        args_use = [handle(a) for a in args]
        kwargs_use = {label: handle(value) for label, value in kwargs.items()}
        # Array-like defaults of the arguments not passed, positionally or by name
        passed = set(positional[: len(args)]) | kwargs.keys()
        for label, default in array_defaults.items():
            if label not in passed:
                kwargs_use[label] = cs.horzcat(default)
        return fun(*args_use, **kwargs_use)

    return wrap


def I3() -> cs.DM:
    """! 3-by-3 identity matrix.

    @return Identity matrix of order 3.
    """
    return cs.DM.eye(3)


def I4() -> cs.DM:
    """! 4-by-4 identity matrix.

    @return Identity matrix of order 4.
    """
    return cs.DM.eye(4)


@arrayify_args
def angvec2r(theta: CasADiArrayType, v: CasADiArrayType) -> CasADiArrayType:
    """! Convert angle and vector orientation to a rotation matrix. This method uses Rodrigue's formula.

    @param theta Angle of rotation (radians).
    @param v Direction vector to rotate about.
    @return Rotation matrix.
    """
    sk = skew(unit(v))
    R = I3() + sin(theta) * sk + (1.0 - cos(theta)) * sk @ sk  # Rodrigue's equation
    return R


@arrayify_args
def log3(R: CasADiArrayType) -> CasADiArrayType:
    """! Logarithm map of a rotation matrix: its rotation vector e = angle * axis.

    The inverse of angvec2r, with an angle in [0, pi]. Smooth at zero rotation (its limit
    there keeps the derivatives finite); singular at an angle of pi, where the axis
    direction is ambiguous.

    @param R A 3-by-3 rotation matrix.
    @return Rotation vector (3-by-1).
    """
    w = 0.5 * cs.vertcat(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
    c = 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0)  # cos(angle); w = sin(angle) * axis
    s2 = cs.dot(w, w)
    # angle/sin(angle) = 1 + s2/6 + ...: below the threshold the constant is exact to 1e-13
    small = cs.logic_and(s2 < 1e-12, c > 0.0)
    s = cs.sqrt(cs.if_else(small, 1.0, s2))  # no sqrt(0): its derivative is infinite
    return cs.if_else(small, 1.0, cs.atan2(s, c) / s) * w


@arrayify_args
def jlog3(e: CasADiArrayType) -> CasADiArrayType:
    """! Jacobian of the logarithm map: de/dt = jlog3(e) @ w for R = angvec2r(|e|, e),
    with w the angular velocity of R in its own frame (R^T dR/dt = skew(w)).

    The inverse of the right Jacobian of SO(3), with its limit at zero rotation.

    @param e Rotation vector (3-by-1), e.g. from log3.
    @return 3-by-3 matrix.
    """
    # k = 1/12 + t2/720 + ...: below the threshold the constant is exact to 1e-9 (and
    # multiplies skew(e)^2, of size t2), avoiding the cancellation in the closed form
    t2 = cs.dot(e, e)
    small = t2 < 1e-6
    t = cs.sqrt(cs.if_else(small, 1.0, t2))
    k = cs.if_else(small, 1.0 / 12.0, 1.0 / t2 - (1.0 + cos(t)) / (2.0 * t * sin(t)))
    E = skew(e)
    return I3() + 0.5 * E + k * E @ E


@arrayify_args
def rpy_rate_matrix(rpy: CasADiArrayType) -> CasADiArrayType:
    """! Matrix that maps the angular velocity w of R = rpy2r(rpy) to the roll-pitch-yaw rates, d(rpy)/dt = rpy_rate_matrix(rpy) @ w.

    R = Rz(yaw) Ry(pitch) Rx(roll), and w is in the frame where R is given (R^T is not
    applied). Singular at a pitch of +-90 degrees.

    @param rpy Roll-Pitch-Yaw angles in radians.
    @return 3-by-3 matrix.
    """
    _, p, y = cs.vertsplit(rpy)
    cp, sp, cy, sy = cos(p), sin(p), cos(y), sin(y)
    return (
        cs.vertcat(
            cs.horzcat(cy, sy, 0.0),
            cs.horzcat(-cp * sy, cp * cy, 0.0),
            cs.horzcat(cy * sp, sy * sp, cp),
        )
        / cp
    )


@arrayify_args
def r2rpy(R: CasADiArrayType) -> CasADiArrayType:
    """! Roll-pitch-yaw angles of a rotation matrix, the inverse of rpy2r(rpy) (R = Rz(yaw) Ry(pitch) Rx(roll)).

    The pitch is in [-pi/2, pi/2]; at +-pi/2 (gimbal lock) roll and yaw are not unique.

    @param R Rotation matrix (3-by-3).
    @return Roll-Pitch-Yaw angles in radians (3-by-1).
    """
    pitch = cs.atan2(-R[2, 0], cs.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    return cs.vertcat(cs.atan2(R[2, 1], R[2, 2]), pitch, cs.atan2(R[1, 0], R[0, 0]))


def vec_jacobian(fun: Callable, x: CasADiArrayType) -> CasADiArrayType:
    """! Jacobian of vec(fun(x)) with respect to x, evaluated at x.

    For a fun of a few variables (e.g. jlog3 or rpy_rate_matrix), differentiated by
    CasADi on its own and then applied to x. The derivative of fun at x in a direction
    dx is reshape(vec_jacobian(fun, x) @ dx) to the shape of fun(x).

    @param fun Function of a column vector, returning an array.
    @param x Point (n-by-1).
    @return Array with fun(x).numel() rows and n columns.
    """
    xs = cs.SX.sym("x", x.shape[0])
    return cs.Function("vec_jacobian", [xs], [cs.jacobian(cs.vec(fun(xs)), xs)])(x)


@arrayify_args
def r2t(R: CasADiArrayType) -> CasADiArrayType:
    """! Convert rotation matrix to a homogeneous transform.

    @param R A 3-by-3 rotation matrix.
    @return Homogenous transformation with given rotation and zero translation.
    """
    return cs.vertcat(
        cs.horzcat(R, cs.DM.zeros(3)),
        cs.DM([[0.0, 0.0, 0.0, 1]]),
    )


@arrayify_args
def rotx(theta: CasADiArrayType) -> CasADiArrayType:
    """! SO(3) rotation about X axis.

    @param theta Angle of rotation (radians).
    @return A 3-by-3 rotation matrix.
    """
    ct, st = cos(theta), sin(theta)
    return cs.vertcat(
        cs.DM([[1.0, 0.0, 0.0]]),
        cs.horzcat(0.0, ct, -st),
        cs.horzcat(0, st, ct),
    )


@arrayify_args
def roty(theta: CasADiArrayType) -> CasADiArrayType:
    """! SO(3) rotation about Y axis.

    @param theta Angle of rotation (radians).
    @return A 3-by-3 rotation matrix.
    """
    ct, st = cos(theta), sin(theta)
    return cs.vertcat(
        cs.horzcat(ct, 0.0, st),
        cs.DM([[0.0, 1.0, 0.0]]),
        cs.horzcat(-st, 0.0, ct),
    )


@arrayify_args
def rotz(theta: CasADiArrayType) -> CasADiArrayType:
    """! SO(3) rotation about Z axis.

    @param theta Angle of rotation (radians).
    @return A 3-by-3 rotation matrix.
    """
    ct, st = cos(theta), sin(theta)
    return cs.vertcat(
        cs.horzcat(ct, -st, 0.0),
        cs.horzcat(st, ct, 0.0),
        cs.DM([[0.0, 0.0, 1.0]]),
    )


@arrayify_args
def rpy2r(rpy: CasADiArrayType, opt: str = "zyx") -> CasADiArrayType:
    """! Roll-pitch-yaw angles to SO(3) rotation matrix.

    @param rpy Roll-Pitch-Yaw angles in radians.
    @param opt Order option. Acceptable inputs:
        - 'xyz'      Rotations about X, Y, Z axes (for a robot gripper)
        - 'zyx'      Rotations about Z, Y, X axes (for a mobile robot, default)
        - 'yxz'      Rotations about Y, X, Z axes (for a camera)
        - 'arm'      Rotations about X, Y, Z axes (for a robot arm)
        - 'vehicle'  Rotations about Z, Y, X axes (for a mobile robot)
        - 'camera'   Rotations about Y, X, Z axes (for a camera)
    @return A 3-by-3 rotation matrix.
    """

    order = ["zyx", "xyz", "yxz", "arm", "vehicle", "camera"]
    r, p, y = cs.vertsplit(rpy)

    if opt in {"xyz", "arm"}:
        return rotx(y) @ roty(p) @ rotz(r)
    elif opt in {"zyx", "vehicle"}:
        return rotz(y) @ roty(p) @ rotx(r)
    elif opt in {"yxz", "camera"}:
        return roty(y) @ rotx(p) @ rotz(r)
    else:
        raise ValueError(f"didn't recognize given option {opt}, only allowed {order}")


@arrayify_args
def rt2tr(R: CasADiArrayType, t: CasADiArrayType) -> CasADiArrayType:
    """! Convert rotation and translation to homogeneous transform.

    @param R A 3-by-3 rotation matrix.
    @param t A vector with 3 elements.
    @return Homogeneous transformation matrix.
    """
    return cs.vertcat(
        cs.horzcat(R, vec(t)),
        cs.DM([[0.0, 0.0, 0.0, 1.0]]),
    )


@arrayify_args
def skew(v: CasADiArrayType) -> CasADiArrayType:
    """! Create skew-symmetric matrix.

    If V (1x1) then (order 2) S =

          | 0  -v |
          | v   0 |

    and if V (1x3) then (order 3) S =

          |  0  -vz   vy |
          | vz    0  -vx |
          |-vy   vx    0 |

    @param v The form of the skew-symmetric matrix, either a scalar or vector with 3 elements.
    @return Skew-symmetric matrix of order 2 or 3.
    """
    if v.shape[0] == 1:
        return cs.vertcat(
            cs.horzcat(0.0, -v),
            cs.horzcat(v, 0.0),
        )
    elif v.shape[0] == 3:
        return cs.vertcat(
            cs.horzcat(0.0, -v[2], v[1]),
            cs.horzcat(v[2], 0.0, -v[0]),
            cs.horzcat(-v[1], v[0], 0.0),
        )
    else:
        raise ValueError("expecting a scalar or 3-vector")


@arrayify_args
def t2r(T: CasADiArrayType) -> CasADiArrayType:
    """! Rotational submatrix.

    @param Homogenous transformation matrix.
    @return A 3-by-3 rotation matrix.
    """
    return T[:3, :3]


@arrayify_args
def invt(T: CasADiArrayType) -> CasADiArrayType:
    """! Inverse of a homogeneous transformation matrix.

    @param T Homogeneous transformation matrix.
    @return Homogeneous transformation matrix such that Tinv @ T = I where I is the identity.
    """
    R = t2r(T)
    t = transl(T)
    return rt2tr(R.T, -R.T @ t)


@arrayify_args
def transl(T: CasADiArrayType) -> CasADiArrayType:
    """! SE(3) translational homogeneous transform.

    @param T Homogeneous transformation matrix.
    @return Translation part of the homogeneous transformation.
    """
    return T[:3, 3]


@arrayify_args
def unit(v: CasADiArrayType) -> CasADiArrayType:
    """! Unitize a vector.

    @param v A vector of order 3.
    @return A vector of order 3 with unit magnitude that is parralel to input vector.
    """
    return v / cs.norm_fro(v)


class Quaternion:
    """! Quaternion class"""

    def __init__(self, x: ArrayType, y: ArrayType, z: ArrayType, w: ArrayType):
        """! Quaternion constructor.

        @param x x-value of the quaternion.
        @param y y-value of quaternion.
        @param z z-value of quaternion.
        @param w w-value of quaternion.
        @return An instance of the Quaternion class.
        """
        self._q = cs.vertcat(x, y, z, w)

    def split(self) -> Sequence[CasADiArrayType]:
        """! Split the quaternion into its xyzw parts.

        @return The xyzw parts of the quaternion.
        """
        return cs.vertsplit(self._q)

    def __mul__(self, quat):
        """! Quaternion multiplication.

        @param quat Another quaternion to multiply.
        @return Quaternion product.
        """
        assert isinstance(quat, Quaternion), "unsupported type"
        x0, y0, z0, w0 = self.split()
        x1, y1, z1, w1 = quat.split()
        return Quaternion(
            x1 * w0 + y1 * z0 - z1 * y0 + w1 * x0,
            -x1 * z0 + y1 * w0 + z1 * x0 + w1 * y0,
            x1 * y0 - y1 * x0 + z1 * w0 + w1 * z0,
            -x1 * x0 - y1 * y0 - z1 * z0 + w1 * w0,
        )

    def sumsqr(self) -> CasADiArrayType:
        """! Sum the square values of the quaternion elements.

        @return Result of the sum of square values of the quaternion.
        """
        return cs.sumsqr(self._q)

    def inv(self):
        """! Quaternion inverse.

        @return Inverse quaternion.
        """
        q = self.getquat()
        qinv = cs.vertcat(-q[:3], q[3]) / self.sumsqr()
        return Quaternion(qinv[0], qinv[1], qinv[2], qinv[3])

    @staticmethod
    def fromrpy(rpy: ArrayType):
        """! Return a quaternion from Roll-Pitch-Yaw angles.

        @param rpy Roll-Pitch-Yaw angles (radians).
        @return An instance of the Quaternion class.
        """

        r, p, y = cs.vertsplit(vec(rpy))
        cr, sr = cs.cos(0.5 * r), cs.sin(0.5 * r)
        cp, sp = cs.cos(0.5 * p), cs.sin(0.5 * p)
        cy, sy = cs.cos(0.5 * y), cs.sin(0.5 * y)

        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        w = cr * cp * cy + sr * sp * sy

        n = cs.sqrt(x * x + y * y + z * z + w * w)
        return Quaternion(x / n, y / n, z / n, w / n)

    @staticmethod
    def fromvec(q: Union[CasADiArrayType, np.ndarray, Sequence[float]]):
        """! Return a quaternion from a quaternion vector array.

        @param q Quaternion as an array.
        @return An instance of the Quaternion class.
        """
        x = q[0]
        y = q[1]
        z = q[2]
        w = q[3]
        return Quaternion(x, y, z, w)

    @staticmethod
    def fromangvec(theta: Union[float, CasADiArrayType], v: ArrayType):
        """! Return a quaternion from angle-vector form.

        @param theta Angle of rotation (radians).
        @param v Direction vector to rotate about.
        @return An instance of the Quaternion class.
        """
        w = cos(0.5 * theta)
        xyz = sin(0.5 * theta) * unit(vec(v))
        x, y, z = cs.vertsplit(xyz)
        return Quaternion(x, y, z, w)

    def getquat(self) -> CasADiArrayType:
        """! Return the quaternion vector.

        @return The quaternion as an array.
        """
        return self._q

    def getrpy(self) -> CasADiArrayType:
        """! Return the quaternion as Roll-Pitch-Yaw angles.

        @return The RPY Euler angles (in radians).
        """
        qx, qy, qz, qw = self.split()

        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = cs.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (qw * qy - qz * qx)

        pitch = cs.if_else(
            cs.fabs(sinp) >= 1.0, cs.sign(sinp) * pi / 2.0, cs.asin(sinp)
        )

        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)

        yaw = cs.atan2(siny_cosp, cosy_cosp)

        return cs.vertcat(roll, pitch, yaw)

    def getrotm(self) -> CasADiArrayType:
        """
        @ return rotation matrix
        R = 1 + 2 * w * skew([x, y, z]) + 2 * skew([x, y, z])**2
        """
        x, y, z, w = self.split()

        return cs.vertcat(
            cs.horzcat(
                1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y
            ),
            cs.horzcat(
                2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x
            ),
            cs.horzcat(
                2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y
            ),
        )
