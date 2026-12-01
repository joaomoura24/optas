import optas
from optas.sx_container import SXContainer
import numpy as np


def to_numpy(A):
    # numpy functions on casadi DM give a casadi FutureWarning, so convert first
    return A.toarray().flatten() if isinstance(A, optas.DM) else A


def isclose(A, B):
    return np.isclose(to_numpy(A), to_numpy(B)).all()


def containers():
    dv = SXContainer()
    dv["x"] = optas.SX.sym("x", 2, 3)
    pr = SXContainer()
    pr["p"] = optas.SX.sym("p", 2)
    return dv, pr


def test_optimization():
    dv, pr = containers()
    x, p = dv.vec(), pr.vec()
    ct = SXContainer()
    ct["c1"] = p[0] * optas.sumsqr(x)
    ct["c2"] = p[1] * x[0]

    opt = optas.optimization.Optimization(dv, pr, ct)
    assert opt.nx == 6 and opt.np == 2
    assert opt.models == [] and opt.constraint_rows == {}
    assert opt.quadratic_cost and not opt.has_discrete_variables()

    # the cost is the sum of the cost terms
    for _ in range(10):
        xv = np.random.uniform(-1, 1, 6)
        pv = np.random.uniform(-1, 1, 2)
        assert isclose(opt.f(xv, pv), pv[0] * np.sum(xv**2) + pv[1] * xv[0])

    # no constraints: empty rows
    assert opt.ncon == 0
    assert opt.con(np.zeros(6), np.zeros(2)).shape == (0, 1)
    assert opt.lbcon(np.zeros(2)).shape == (0, 1)


def test_quadratic_cost():
    dv, pr = containers()
    ct = SXContainer()
    ct["c"] = optas.cos(optas.sumsqr(dv.vec()))
    assert not optas.optimization.Optimization(dv, pr, ct).quadratic_cost


def test_constraint_rows():
    dv, pr = containers()
    x, p = dv.vec(), pr.vec()
    ct = SXContainer()
    ct["c"] = optas.sumsqr(x)
    rows = {
        "eq": (0.0, x[0] - 1.0, 0.0),  # scalar bounds
        "ineq": (0.0, x[1:3] ** 2, optas.inf),
        "box": (optas.DM([-1.0, -2.0]), x[3:5], optas.DM([1.0, 2.0])),  # array bounds
        "param": (p[0], x[5], p[0] + p[1]),  # bounds that depend on parameters
    }
    opt = optas.optimization.Optimization(dv, pr, ct, rows)

    # one row per element, in the order the constraints were given
    assert list(opt.constraint_rows) == ["eq", "ineq", "box", "param"]
    assert opt.ncon == 6
    xv = np.arange(1.0, 7.0)
    pv = np.array([0.5, 1.5])
    assert isclose(opt.con(xv, pv), [0.0, 4.0, 9.0, 4.0, 5.0, 6.0])
    assert isclose(opt.lbcon(pv), [0.0, 0.0, 0.0, -1.0, -2.0, 0.5])
    assert isclose(opt.ubcon(pv), [0.0, np.inf, np.inf, 1.0, 2.0, 2.0])


def test_discrete_variables():
    dv, pr = containers()
    dv["n"] = optas.SX.sym("n")
    dv.variable_is_discrete("n")
    ct = SXContainer()
    ct["c"] = optas.sumsqr(dv.vec())
    assert optas.optimization.Optimization(dv, pr, ct).has_discrete_variables()
