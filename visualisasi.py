from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from line_search import NAMA_LINE_SEARCH
from optimizers import HasilOptimisasi, minimize
from pencarian_langkah import DEFAULT_OUTPUT_DIR, jalankan_uji_i, pilih_metode
from rosenbrock import MAX_ITER, TITIK_AWAL, TOL_GRAD, X_STAR

DPI = 200
WARNA_VARIAN = {"FR": "tab:blue", "PR+": "tab:cyan", "BFGS": "tab:red", "DFP": "tab:pink"}
GARIS_VARIAN = {"FR": "-", "PR+": "--", "BFGS": "-", "DFP": "--"}
MARKER_VARIAN = {"FR": "^", "PR+": "o", "BFGS": "s", "DFP": "d"}


def setara_akurasi(res_a: HasilOptimisasi, res_b: HasilOptimisasi, tol_relatif: float = 0.05) -> bool:
    if not (res_a.konvergen and res_b.konvergen):
        return False

    maks_err = max(res_a.jarak_ke_min, res_b.jarak_ke_min, 1e-16)
    maks_f = max(res_a.f, res_b.f, 1e-20)

    selisih_rel_err = abs(res_a.jarak_ke_min - res_b.jarak_ke_min) / maks_err
    selisih_rel_f = abs(res_a.f - res_b.f) / maks_f

    return selisih_rel_err <= tol_relatif and selisih_rel_f <= tol_relatif


def jalankan_uji_iv(line_search: str = "binary"):
    x0 = TITIK_AWAL[1]
    konfigurasi = [
        ("CGM", "FR"),
        ("CGM", "PR+"),
        ("Quasi-Newton", "BFGS"),
        ("Quasi-Newton", "DFP"),
    ]

    hasil_uji1 = [
        minimize(
            algoritma=algoritma,
            varian=varian,
            line_search=line_search,
            x0=x0,
            tol=TOL_GRAD,
            max_iter=MAX_ITER,
        )
        for algoritma, varian in konfigurasi
    ]

    terpilih: dict[str, HasilOptimisasi] = {}
    ringkasan_seleksi: list[dict] = []

    for algoritma in ("CGM", "Quasi-Newton"):
        kandidat = [h for h in hasil_uji1 if h.algoritma == algoritma]
        v1, v2 = kandidat[0], kandidat[1]
        is_setara = setara_akurasi(v1, v2)

        if is_setara:
            pilihan = min(kandidat, key=lambda item: (item.iterasi, item.n_g))
            alasan = (
                f"Akurasi akhir setara (selisih relatif ||x - x*||_2 <= 5%); "
                f"dipilih {pilihan.varian} berdasarkan iterasi minimum "
                f"({pilihan.iterasi} iterasi) dan evaluasi gradien paling sedikit "
                f"({pilihan.n_g} evaluasi)."
            )
        else:
            pilihan = min(
                kandidat,
                key=lambda item: (item.jarak_ke_min, item.grad_norm, item.iterasi),
            )
            alasan = (
                f"Akurasi akhir tidak setara; dipilih {pilihan.varian} karena galat "
                f"||x - x*||_2 ({pilihan.jarak_ke_min:.4e}) dan ||grad f||_2 "
                f"({pilihan.grad_norm:.4e}) lebih kecil serta iterasi lebih sedikit "
                f"({pilihan.iterasi} iterasi)."
            )

        terpilih[algoritma] = pilihan
        ringkasan_seleksi.append(
            {
                "algoritma": algoritma,
                "varian_1": v1.varian,
                "varian_2": v2.varian,
                "akurasi_setara": is_setara,
                "varian_terpilih": pilihan.varian,
                "iterasi": pilihan.iterasi,
                "n_f": pilihan.n_f,
                "n_g": pilihan.n_g,
                "f_akhir": pilihan.f,
                "grad_norm_akhir": pilihan.grad_norm,
                "jarak_ke_min": pilihan.jarak_ke_min,
                "alasan": alasan,
            }
        )

    return hasil_uji1, terpilih, ringkasan_seleksi


def _simpan_csv_seleksi(ringkasan_seleksi: list[dict], out: Path) -> None:
    path_csv = out / "iv_seleksi_uji1.csv"
    with path_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "algoritma",
                "varian_terpilih",
                "akurasi_setara",
                "iterasi",
                "evaluasi_f",
                "evaluasi_grad",
                "f_akhir",
                "grad_norm_akhir",
                "jarak_ke_min_akhir",
            ]
        )
        for s in ringkasan_seleksi:
            writer.writerow(
                [
                    s["algoritma"],
                    s["varian_terpilih"],
                    s["akurasi_setara"],
                    s["iterasi"],
                    s["n_f"],
                    s["n_g"],
                    f"{s['f_akhir']:.12e}",
                    f"{s['grad_norm_akhir']:.12e}",
                    f"{s['jarak_ke_min']:.12e}",
                ]
            )


def _cetak_ringkasan_seleksi(
    hasil_uji1: list[HasilOptimisasi], ringkasan_seleksi: list[dict], line_search: str
) -> None:
    x0 = TITIK_AWAL[1]
    print(f"Metode pencarian langkah: {NAMA_LINE_SEARCH[line_search]}")
    print(f"Titik awal Uji 1        : ({x0[0]:g}, {x0[1]:g})\n")
    print(
        f"{'Algoritma':<14} {'Varian':<8} {'Iter':>6} {'Eval f':>8} {'Eval gf':>9} "
        f"{'f akhir':>14} {'||grad f||_2':>14} {'||x - x*||_2':>14}"
    )
    print("-" * 93)
    for h in hasil_uji1:
        print(
            f"{h.algoritma:<14} {h.varian:<8} {h.iterasi:>6d} {h.n_f:>8d} {h.n_g:>9d} "
            f"{h.f:>14.6e} {h.grad_norm:>14.6e} {h.jarak_ke_min:>14.6e}"
        )

    print("\nKeputusan seleksi varian Uji 1:")
    for s in ringkasan_seleksi:
        print(f"- {s['algoritma']} -> {s['varian_terpilih']} (setara={s['akurasi_setara']})")
        print(f"  {s['alasan']}")


def gambar_iv_lintasan(terpilih: dict[str, HasilOptimisasi], out: Path) -> None:
    x_grid = np.linspace(-3.7, 2.7, 500)
    y_grid = np.linspace(-0.8, 12.2, 500)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = 100.0 * (Y - X**2) ** 2 + (1.0 - X) ** 2
    Z_plot = np.maximum(Z, 1e-8)
    level_kontur = np.logspace(-3, 4.5, 24)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharex=True, sharey=True)

    for ax, algoritma in zip(axes, ("CGM", "Quasi-Newton")):
        r = terpilih[algoritma]
        pts = np.array(r.jalur, dtype=float)
        warna = WARNA_VARIAN[r.varian]
        marker_step = MARKER_VARIAN[r.varian]

        cf = ax.contourf(
            X,
            Y,
            Z_plot,
            levels=np.logspace(-4, 4.6, 65),
            norm=LogNorm(vmin=1e-4, vmax=4e4),
            cmap="viridis",
            alpha=0.22,
        )
        ax.contour(
            X,
            Y,
            Z_plot,
            levels=level_kontur,
            norm=LogNorm(vmin=1e-3, vmax=3e4),
            colors="dimgray",
            linewidths=0.65,
            alpha=0.65,
        )

        x_lembah = np.linspace(-3.5, 2.6, 400)
        ax.plot(
            x_lembah,
            x_lembah**2,
            ls=":",
            color="black",
            lw=0.9,
            alpha=0.55,
            label=r"Lembah $y = x^2$",
        )

        ax.plot(
            pts[:, 0],
            pts[:, 1],
            ls="-",
            marker=marker_step,
            markersize=3.6,
            lw=1.3,
            color=warna,
            label=f"Lintasan {r.varian} ({r.iterasi} iterasi)",
            zorder=4,
        )

        ax.scatter(
            pts[0, 0],
            pts[0, 1],
            s=80,
            marker="^",
            color="tab:green",
            edgecolors="black",
            linewidths=0.8,
            label=r"Titik awal $x_0 = (-1.2, 1)$",
            zorder=6,
        )
        ax.scatter(
            pts[-1, 0],
            pts[-1, 1],
            s=90,
            marker="D",
            color="tab:orange",
            edgecolors="black",
            linewidths=0.8,
            label=r"Titik akhir $x_{akhir}$",
            zorder=6,
        )
        ax.scatter(
            X_STAR[0],
            X_STAR[1],
            s=140,
            marker="*",
            color="gold",
            edgecolors="black",
            linewidths=0.9,
            label=r"Minimum $x^* = (1, 1)$",
            zorder=7,
        )

        ax.set_title(f"{algoritma} ({r.varian}) — {r.iterasi} iterasi", fontsize=10)
        ax.set_xlabel("$x$")
        ax.set_xlim(-3.7, 2.7)
        ax.set_ylim(-0.8, 12.2)
        ax.grid(True, ls="--", lw=0.4, alpha=0.4)
        ax.legend(loc="lower left", fontsize=8, framealpha=0.92)

    axes[0].set_ylabel("$y$")
    fig.suptitle(
        r"Uji 1 ($x_0 = (-1.2, 1)$): Lintasan $x_k$ pada Kontur Rosenbrock (Skala Log)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 0.91, 0.95))
    cbar_ax = fig.add_axes([0.925, 0.13, 0.016, 0.76])
    cbar = fig.colorbar(cf, cax=cbar_ax)
    cbar.set_label(r"Nilai fungsi $f(x, y)$ (skala log)")

    path = out / "iv_lintasan.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path.name}")


def gambar_iv_gradnorm(terpilih: dict[str, HasilOptimisasi], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.2))

    for algoritma in ("CGM", "Quasi-Newton"):
        r = terpilih[algoritma]
        nama = f"{'CGM' if r.algoritma == 'CGM' else 'QN'} {r.varian} ({r.iterasi} iterasi)"
        ax.semilogy(
            range(len(r.riwayat_grad_norm)),
            r.riwayat_grad_norm,
            color=WARNA_VARIAN[r.varian],
            ls=GARIS_VARIAN[r.varian],
            marker=MARKER_VARIAN[r.varian],
            markersize=3.8,
            lw=1.4,
            label=nama,
        )

    ax.axhline(TOL_GRAD, color="gray", ls=":", lw=1.1, label="toleransi $10^{-6}$")
    ax.set_title(
        r"Uji 1 ($x_0 = (-1.2, 1)$): Norma Gradien $\|\nabla f(x_k)\|_2$ per Iterasi",
        fontsize=11,
    )
    ax.set_xlabel("iterasi $k$")
    ax.set_ylabel(r"$\|\nabla f(x_k)\|_2$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    path = out / "iv_gradnorm.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  {path.name}")


def main(argv: Sequence[str] | None = None) -> dict[str, HasilOptimisasi]:
    parser = argparse.ArgumentParser(description="Seleksi varian dan visualisasi soal 1(iv).")
    parser.add_argument("--line-search", choices=tuple(NAMA_LINE_SEARCH), default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    ls = args.line_search if args.line_search is not None else pilih_metode(jalankan_uji_i())
    hasil_uji1, terpilih, ringkasan_seleksi = jalankan_uji_iv(ls)
    _simpan_csv_seleksi(ringkasan_seleksi, out)
    _cetak_ringkasan_seleksi(hasil_uji1, ringkasan_seleksi, ls)
    return terpilih


if __name__ == "__main__":
    out_dir = DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    terpilih_iv = main(["--output-dir", str(out_dir)])
    gambar_iv_lintasan(terpilih_iv, out_dir)
    gambar_iv_gradnorm(terpilih_iv, out_dir)