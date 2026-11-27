from __future__ import annotations

import math

Vektor = list[float]
Matriks = list[list[float]]

def dot(u: Vektor, v: Vektor) -> float:
    s = 0.0
    for i in range(len(u)):
        s += u[i] * v[i]
    return s


def norm2(v: Vektor) -> float:
    return math.sqrt(dot(v, v))


def tambah(u: Vektor, v: Vektor) -> Vektor:
    return [u[i] + v[i] for i in range(len(u))]


def kurang(u: Vektor, v: Vektor) -> Vektor:
    return [u[i] - v[i] for i in range(len(u))]


def skala(c: float, v: Vektor) -> Vektor:
    return [c * v[i] for i in range(len(v))]


def axpy(x: Vektor, alpha: float, d: Vektor) -> Vektor:
    """x + alpha * d"""
    return [x[i] + alpha * d[i] for i in range(len(x))]

def identitas(n: int) -> Matriks:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def salin(A: Matriks) -> Matriks:
    return [baris[:] for baris in A]


def transpose(A: Matriks) -> Matriks:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def matvec(A: Matriks, v: Vektor) -> Vektor:
    return [dot(A[i], v) for i in range(len(A))]


def matmul(A: Matriks, B: Matriks) -> Matriks:
    n, m, p = len(A), len(B), len(B[0])
    C = [[0.0] * p for _ in range(n)]
    for i in range(n):
        for j in range(p):
            s = 0.0
            for k in range(m):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


def outer(u: Vektor, v: Vektor) -> Matriks:
    return [[u[i] * v[j] for j in range(len(v))] for i in range(len(u))]


def mat_tambah(A: Matriks, B: Matriks) -> Matriks:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_kurang(A: Matriks, B: Matriks) -> Matriks:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_skala(c: float, A: Matriks) -> Matriks:
    return [[c * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def gauss_partial_pivot_solve(A: Matriks, b: Vektor) -> Vektor:
    M = salin(A)
    r = b[:]
    n = len(M)
    for k in range(n - 1):
        p = k
        for i in range(k + 1, n):
            if abs(M[i][k]) > abs(M[p][k]):
                p = i
        if M[p][k] == 0.0:
            raise ZeroDivisionError("matriks singular")
        if p != k:
            M[k], M[p] = M[p], M[k]
            r[k], r[p] = r[p], r[k]
        for i in range(k + 1, n):
            m = M[i][k] / M[k][k]
            for j in range(k + 1, n):
                M[i][j] -= m * M[k][j]
            M[i][k] = 0.0
            r[i] -= m * r[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if M[i][i] == 0.0:
            raise ZeroDivisionError("matriks singular")
        s = r[i]
        for j in range(i + 1, n):
            s -= M[i][j] * x[j]
        x[i] = s / M[i][i]
    return x
