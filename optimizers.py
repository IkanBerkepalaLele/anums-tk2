from __future__ import annotations

from dataclasses import dataclass, field

from helper import (
    Matriks,
    Vektor,
    axpy,
    dot,
    gauss_partial_pivot_solve,
    identitas,
    kurang,
    mat_kurang,
    mat_skala,
    mat_tambah,
    matmul,
    matvec,
    norm2,
    outer,
    skala,
    transpose,
)
from line_search import BUTUH_F, LINE_SEARCH
from rosenbrock import MAX_ITER, TOL_GRAD, X_STAR, Rosenbrock

def beta_fr(g_new: Vektor, g_old: Vektor, d_old: Vektor) -> float:
    return dot(g_new, g_new) / dot(g_old, g_old)


def beta_prp(g_new: Vektor, g_old: Vektor, d_old: Vektor) -> float:
    return max(0.0, dot(g_new, kurang(g_new, g_old)) / dot(g_old, g_old))


BETA = {"FR": beta_fr, "PR+": beta_prp}

def update_bfgs(B: Matriks, s: Vektor, y: Vektor) -> Matriks:
    Bs = matvec(B, s)
    suku_kurang = mat_skala(1.0 / dot(s, Bs), outer(Bs, Bs))
    suku_tambah = mat_skala(1.0 / dot(y, s), outer(y, y))
    return mat_tambah(mat_kurang(B, suku_kurang), suku_tambah)


def update_dfp(B: Matriks, s: Vektor, y: Vektor) -> Matriks:
    rho = 1.0 / dot(y, s)
    kiri = mat_kurang(identitas(len(s)), mat_skala(rho, outer(y, s)))
    tengah = matmul(matmul(kiri, B), transpose(kiri))
    return mat_tambah(tengah, mat_skala(rho, outer(y, y)))


UPDATE_QN = {"BFGS": update_bfgs, "DFP": update_dfp}

class ArahCGM:
    algoritma = "CGM"

    def __init__(self, varian: str) -> None:
        self.varian = varian
        self._beta = BETA[varian]
        self.d: Vektor | None = None
        self.skip = 0

    def arah(self, g: Vektor) -> Vektor:
        if self.d is None:
            self.d = skala(-1.0, g)
        return self.d

    def reset(self, g: Vektor) -> Vektor:
        self.d = skala(-1.0, g)
        return self.d

    def perbarui(self, s: Vektor, y: Vektor, g_old: Vektor, g_new: Vektor) -> None:
        beta = self._beta(g_new, g_old, self.d)
        self.d = axpy(skala(-1.0, g_new), beta, self.d)


class ArahQuasiNewton:
    algoritma = "Quasi-Newton"

    def __init__(self, varian: str, n: int = 2) -> None:
        self.varian = varian
        self._update = UPDATE_QN[varian]
        self.n = n
        self.B = identitas(n)
        self.skip = 0

    def arah(self, g: Vektor) -> Vektor:
        try:
            return gauss_partial_pivot_solve(self.B, skala(-1.0, g))
        except ZeroDivisionError:
            return self.reset(g)

    def reset(self, g: Vektor) -> Vektor:
        self.B = identitas(self.n)
        return skala(-1.0, g)

    def perbarui(self, s: Vektor, y: Vektor, g_old: Vektor, g_new: Vektor) -> None:
        if dot(y, s) <= 1e-12 * norm2(s) * norm2(y):
            self.skip += 1
            return
        self.B = self._update(self.B, s, y)


def buat_arah(algoritma: str, varian: str):
    if algoritma == "CGM":
        return ArahCGM(varian)
    if algoritma == "Quasi-Newton":
        return ArahQuasiNewton(varian)
    raise ValueError(algoritma)

@dataclass
class HasilOptimisasi:
    algoritma: str
    varian: str
    line_search: str
    x0: Vektor
    x: Vektor
    f: float
    grad_norm: float
    iterasi: int
    n_f: int
    n_g: int
    konvergen: bool
    status: str
    restart: int
    skip: int
    jalur: list[Vektor] = field(default_factory=list)
    riwayat_grad_norm: list[float] = field(default_factory=list)
    riwayat_alpha: list[float] = field(default_factory=list)
    iterasi_restart: list[int] = field(default_factory=list)
    @property
    def jarak_ke_min(self) -> float:
        return norm2(kurang(self.x, X_STAR))


def minimize(
    algoritma: str,
    varian: str,
    line_search: str,
    x0: Vektor,
    tol: float = TOL_GRAD,
    max_iter: int = MAX_ITER,
) -> HasilOptimisasi:
    """Iterasi x_{k+1} = x_k + alpha_k d_k sampai ||g_k||_2 <= tol atau max_iter iterasi."""
    problem = Rosenbrock()
    cari_langkah = LINE_SEARCH[line_search]
    butuh_f = BUTUH_F[line_search]
    arah = buat_arah(algoritma, varian)

    x = [float(v) for v in x0]
    g = problem.grad(x)
    fx = problem.f(x) if butuh_f else None
    gn = norm2(g)
    jalur = [x[:]]
    riwayat = [gn]
    riwayat_alpha: list[float] = []
    iterasi_restart: list[int] = []
    restart = 0
    status = "maks iterasi"
    k = 0

    while True:
        if gn <= tol:
            status = "konvergen"
            break
        if k >= max_iter:
            break

        d = arah.arah(g)
        gtd = dot(g, d)
        if not gtd < 0.0:
            d = arah.reset(g)
            gtd = dot(g, d)
            restart += 1
            iterasi_restart.append(k)

        hasil = cari_langkah(problem, x, d, fx, gtd)
        if not hasil.ok:
            status = "line search gagal: " + hasil.pesan
            break

        x_baru = axpy(x, hasil.alpha, d)
        g_baru = problem.grad(x_baru)
        if butuh_f:
            fx = hasil.f_baru if hasil.f_baru is not None else problem.f(x_baru)

        arah.perbarui(kurang(x_baru, x), kurang(g_baru, g), g, g_baru)
        x, g = x_baru, g_baru
        gn = norm2(g)
        k += 1
        jalur.append(x[:])
        riwayat.append(gn)
        riwayat_alpha.append(hasil.alpha)

    f_akhir = fx if fx is not None else problem.f(x)

    return HasilOptimisasi(
        algoritma=algoritma,
        varian=varian,
        line_search=line_search,
        x0=[float(v) for v in x0],
        x=x,
        f=f_akhir,
        grad_norm=gn,
        iterasi=k,
        n_f=problem.n_f,
        n_g=problem.n_g,
        konvergen=status == "konvergen",
        status=status,
        restart=restart,
        skip=arah.skip,
        jalur=jalur,
        riwayat_grad_norm=riwayat,
        riwayat_alpha=riwayat_alpha,
        iterasi_restart=iterasi_restart,
    )
