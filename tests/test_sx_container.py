import pytest
import numpy as np
import optas
from optas.sx_container import SXContainer


def test_setitem():
    a = SXContainer({"xa": optas.SX.sym("xa"), "ya": optas.SX.sym("ya")})
    a["b"] = optas.SX.sym("b")  # this should not fail
    with pytest.raises(AssertionError):
        a["xa"] = None  # pyright: ignore[reportArgumentType]
    with pytest.raises(KeyError):
        a["xa"] = optas.SX.sym("xa")


def test_discrete():
    a = SXContainer({"x": optas.SX.sym("x", 2), "y": optas.SX.sym("y")})
    assert not a.has_discrete_variables()
    a.variable_is_discrete("x")
    assert a.has_discrete_variables()
    assert a.discrete() == [True, True, False]
    # discrete labels must not leak into other containers
    assert not SXContainer({"z": optas.SX.sym("z")}).has_discrete_variables()


def test_vec():
    a = SXContainer({"xa": optas.SX.sym("xa"), "ya": optas.SX.sym("ya")})
    assert a.vec().numel() == 2


def test_dict2vec_vec2dict():
    a = SXContainer({"x": optas.SX.sym("x"), "A": optas.SX.sym("A", 2, 3)})
    assert a.numel() == 7
    A = np.arange(6.0).reshape(2, 3)
    v = a.dict2vec({"x": 1.0, "A": A})
    assert isinstance(v, np.ndarray) and v.shape == (7,)
    assert np.array_equal(v, [1.0, 0.0, 3.0, 1.0, 4.0, 2.0, 5.0])  # column-major
    d = a.vec2dict(v)
    assert list(d) == ["x", "A"]
    assert isinstance(d["A"], optas.DM) and d["A"].shape == (2, 3)
    assert float(d["x"]) == 1.0 and np.array_equal(d["A"].toarray(), A)
    assert np.array_equal(a.dict2vec(a.vec2dict(optas.DM(v))), v)

    # missing labels are zero; out is written in place
    out = np.full(7, 9.0)
    assert a.dict2vec({"x": 2.0}, out=out) is out
    assert np.array_equal(out, [2.0] + [0.0] * 6)

    with pytest.raises(ValueError, match="unknown labels"):
        a.dict2vec({"z": 1.0})
    with pytest.raises(ValueError):
        a.dict2vec({"A": np.ones(5)})  # wrong size
    with pytest.raises(ValueError):
        a.vec2dict(np.ones(6))
