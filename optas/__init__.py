import casadi as cs
from casadi import *  # pyright: ignore[reportWildcardImportFromLibrary]
from .spatialmath import *
from .models import RobotModel as RobotModel
from .models import TaskModel as TaskModel
from .builder import OptimizationBuilder as OptimizationBuilder
from .solver import CasADiSolver as CasADiSolver


def __getattr__(name):
    # Import the visualizer (and viser) only when it is first used
    if name == "Visualizer":
        from .visualize import Visualizer

        return Visualizer
    raise AttributeError(f"module 'optas' has no attribute '{name}'")


@arrayify_args
def deg2rad(x: CasADiArrayType) -> Union[cs.DM, cs.SX]:
    """! Convert degrees to radians.

    @param x An array containing angles in degrees.
    @return An array containing angles in radians.
    """
    return (pi / 180.0) * x


@arrayify_args
def rad2deg(x: CasADiArrayType) -> Union[cs.DM, cs.SX]:
    """! Convert radians to degrees.

    @param x An array containing angles in radians.
    @return An array containing angles in degrees.
    """
    return (180.0 / pi) * x


@arrayify_args
def clip(
    x: CasADiArrayType, lo: CasADiArrayType, hi: CasADiArrayType
) -> Union[cs.DM, cs.SX]:
    """! Clip (limit) the values in an array.

    @param x Array containing elements to clip.
    @param lo Minimum value.
    @param hi Maximum value.
    @return An array with the elements of x, but where values < lo are replaced with lo, and those > hi with hi.
    """
    return cs.fmax(cs.fmin(x, hi), lo)
