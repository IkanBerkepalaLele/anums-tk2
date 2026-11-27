from __future__ import annotations

import math
from dataclasses import dataclass

from helper import Vektor, axpy, dot
from rosenbrock import Rosenbrock

BISECTION_WIDTH = 1e-6
ARMIJO_C1 = 1e-4
ARMIJO_RHO = 0.5


@dataclass
class HasilLangkah:
    alpha: float
    ok: bool
    f_baru: float | None = None
    pesan: str = ""


def binary_search(
    problem: Rosenbrock,
    x: Vektor,
    d: Vektor,
    fx: float | None,
    gtd: float,
    width: float = BISECTION_WIDTH,
    alpha0: float = 1.0,
    max_expand: int = 60,
) -> HasilLangkah:
    del fx
    if not gtd < 0.0:
        return HasilLangkah(0.0, False, pesan="d bukan arah turun")

    def dphi(alpha: float) -> float:
        return dot(problem.grad(axpy(x, alpha, d)), d)

    a, b = 0.0, alpha0
    for _ in range(max_expand):
        db = dphi(b)
        if not math.isfinite(db) or db > 0.0:
            break
        if db == 0.0:
            return HasilLangkah(b, True)
        a, b = b, 2.0 * b
    else:
        return HasilLangkah(0.0, False, pesan="bracketing gagal")

    while b - a >= width:
        m = 0.5 * (a + b)
        dm = dphi(m)
        if not math.isfinite(dm) or dm > 0.0:
            b = m
        elif dm < 0.0:
            a = m
        else:
            return HasilLangkah(m, True)
    return HasilLangkah(0.5 * (a + b), True)


def armijo_backtracking(
    problem: Rosenbrock,
    x: Vektor,
    d: Vektor,
    fx: float | None,
    gtd: float,
    c1: float = ARMIJO_C1,
    rho: float = ARMIJO_RHO,
    alpha0: float = 1.0,
    max_halving: int = 60,
) -> HasilLangkah:
    if fx is None:
        raise ValueError("Armijo memerlukan f(x_k)")
    if not gtd < 0.0:
        return HasilLangkah(0.0, False, pesan="d bukan arah turun")

    alpha = alpha0
    for _ in range(max_halving + 1):
        f_baru = problem.f(axpy(x, alpha, d))
        if f_baru <= fx + c1 * alpha * gtd:
            return HasilLangkah(alpha, True, f_baru=f_baru)
        alpha *= rho
    return HasilLangkah(0.0, False, pesan="Armijo gagal setelah %d halving" % max_halving)


LINE_SEARCH = {
    "binary": binary_search,
    "armijo": armijo_backtracking,
}

NAMA_LINE_SEARCH = {
    "binary": "Binary search",
    "armijo": "Armijo",
}

BUTUH_F = {"binary": False, "armijo": True}
