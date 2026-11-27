from __future__ import annotations

from helper import Vektor

X_STAR: Vektor = [1.0, 1.0]
TOL_GRAD = 1e-6
MAX_ITER = 10_000
TITIK_AWAL: dict[int, Vektor] = {
    1: [-1.2, 1.0],
    2: [3.0, -2.0],
}


def rosenbrock(p: Vektor) -> float:
    x, y = p[0], p[1]
    r = y - x * x
    s = 1.0 - x
    return 100.0 * r * r + s * s


def rosenbrock_grad(p: Vektor) -> Vektor:
    x, y = p[0], p[1]
    r = y - x * x
    return [-400.0 * x * r - 2.0 * (1.0 - x), 200.0 * r]


class Rosenbrock:
    def __init__(self) -> None:
        self.n_f = 0
        self.n_g = 0

    def f(self, p: Vektor) -> float:
        self.n_f += 1
        return rosenbrock(p)

    def grad(self, p: Vektor) -> Vektor:
        self.n_g += 1
        return rosenbrock_grad(p)
