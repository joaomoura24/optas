"""! @brief Definition of the SXContainer class."""

import collections
import casadi as cs
import numpy as np
from typing import List, Dict, Mapping, Tuple, Optional

from .spatialmath import ArrayType

## SX type: https://web.casadi.org/docs/#document-symbolic
SX = cs.casadi.SX

## DM type: https://web.casadi.org/docs/#dm
DM = cs.casadi.DM


class SXContainer(collections.OrderedDict):
    """! Container for SX variables"""

    def __init__(self, *args, **kwargs):
        ## Dict[str, bool]: labels for each item in dict, true means variables are discrete
        self.is_discrete = {}
        self._layout = {}  # cache of layout(), cleared when an item is added
        super().__init__(*args, **kwargs)

    def __setitem__(self, label: str, value: SX) -> None:
        """! Set new SX item.

        @param label Name for the new item.
        @param value An array containing symbolic data.
        """
        assert isinstance(
            value, (SX, float)
        ), f"value must be of type casadi.casadi.SX/float, not {type(value)}"
        if label in self:
            raise KeyError(f"'{label}' already exists")
        super().__setitem__(label, cs.SX(value))
        self._layout = {}
        self.is_discrete[label] = (
            False  # assume non-discrete, otherwise variable_is_discrete(..) should be called
        )

    def variable_is_discrete(self, label: str) -> None:
        """! Specify that a given variable is discrete.

        @param label Name for a specific item that appears in the SXContainer instance.
        """
        assert label in self, f"'{label}' was not found"
        self.is_discrete[label] = True

    def has_discrete_variables(self) -> bool:
        """! True if any of the variables in container are discrete, False otherwise.

        @return Boolean indicating if the SXContainer instance contains discrete variables.
        """
        return any(self.is_discrete.values())

    def discrete(self) -> List[bool]:
        """! Returns a list containing discrete classification of each variable.

        @return List of booleans for each variable, the boolean indicates whether the symbolic variable is considered discrete.
        """
        out = []
        for label, value in self.items():
            m, n = value.shape
            out += [self.is_discrete[label]] * (m * n)
        return out

    def vec(self) -> SX:
        """! Vectorize SXContainer.

        @return Array containing the vectorized form for the instance.
        """
        values = list(cs.vec(value) for value in self.values())
        return cs.vertcat(*values)

    def numel(self) -> int:
        """! Return the number of elements.

        @return Number of elements in the SXContainer instance.
        """
        layout = self.layout()
        return next(reversed(layout.values()))[0].stop if layout else 0

    def layout(self) -> Dict[str, Tuple[slice, Tuple[int, int]]]:
        """! Position and shape of each item in the vectorized container.

        @return Dictionary mapping each label to its slice in vec() and its shape.
        """
        if len(self._layout) != len(self):  # items were added or removed
            self._layout, start = {}, 0
            for label, value in self.items():
                self._layout[label] = (slice(start, start + value.numel()), value.shape)
                start += value.numel()
        return self._layout

    def vec2dict(self, vec: ArrayType) -> Dict[str, DM]:
        """! Split a vector with the layout of the container into a dictionary.

        @param vec Vector with numel() elements (DM, numpy array or list).
        @return Dictionary {label: value}, each value a DM of the item's shape.
        """
        vec = cs.vec(vec if isinstance(vec, DM) else DM(vec))
        layout = self.layout()
        if vec.numel() != self.numel():
            raise ValueError(f"vec has {vec.numel()} elements, expected {self.numel()}")
        offsets = [sl.start for sl, _ in layout.values()] + [vec.numel()]
        out = {}
        for (label, (_, shape)), v in zip(layout.items(), cs.vertsplit(vec, offsets)):
            out[label] = v if shape[1] == 1 else cs.reshape(v, *shape)
        return out

    def dict2vec(
        self, d: Mapping[str, ArrayType], out: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """! Vectorize a dictionary {label: value} with the layout of the container.

        Labels missing from d are zero; unknown labels and wrong sizes raise a ValueError.

        @param d Dictionary of values, each with the shape of its item (or as many elements, column-major).
        @param out Numpy array of numel() elements to write into, in place. Default: a new array.
        @return The vector, out when it is given.
        """
        layout = self.layout()
        unknown = [label for label in d if label not in layout]
        if unknown:
            raise ValueError(
                f"unknown labels {unknown}, expected some of {list(layout)}"
            )
        if out is None:
            out = np.zeros(self.numel())
        else:
            out[:] = 0.0
        for label, value in d.items():
            sl, shape = layout[label]
            v = np.asarray(value, dtype=float).ravel(order="F")
            if v.size != sl.stop - sl.start:
                raise ValueError(
                    f"'{label}' has {v.size} elements, expected shape {shape}"
                )
            out[sl] = v
        return out
