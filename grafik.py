from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt 

from helper import kurang, norm2 
from line_search import NAMA_LINE_SEARCH  
from pencarian_langkah import DEFAULT_OUTPUT_DIR, jalankan_uji_i, pilih_metode 
from perbandingan_varian import jalankan_uji_iii 
from rosenbrock import TITIK_AWAL, X_STAR, rosenbrock  
from visualisasi import gambar_iv_gradnorm, gambar_iv_lintasan, jalankan_uji_iv

DPI = 200
WARNA_LS = {"binary": "tab:blue", "armijo": "tab:orange"}
WARNA_VARIAN = {"FR": "tab:blue", "PR+": "tab:cyan", "BFGS": "tab:red", "DFP": "tab:pink"}
GARIS_VARIAN = {"FR": "-", "PR+": "--", "BFGS": "-", "DFP": "--"}


def _judul_uji(uji: int) -> str:
    x0 = TITIK_AWAL[uji]
    return f"Uji {uji}: $x_0 = ({x0[0]:g}, {x0[1]:g})$"


def _simpan(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  {path.name}")


def _label_batang(ax, bars, fmt="{:,.0f}") -> None:
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h).replace(",", "."), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")

def gambar_i_gradnorm(hasil_i, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, uji in zip(axes, TITIK_AWAL):
        for u, r in hasil_i:
            if u != uji:
                continue
            ax.semilogy(range(len(r.riwayat_grad_norm)), r.riwayat_grad_norm,
                        color=WARNA_LS[r.line_search], lw=1.2,
                        label=f"{NAMA_LINE_SEARCH[r.line_search]} ({r.iterasi} iterasi)")
        ax.axhline(1e-6, color="gray", ls=":", lw=1, label="toleransi $10^{-6}$")
        ax.set_title(_judul_uji(uji))
        ax.set_xlabel("iterasi $k$")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"$\|\nabla f(x_k)\|_2$")
    fig.suptitle("CGM PR+: norma gradien per iterasi untuk kedua metode pencarian langkah", fontsize=11)
    _simpan(fig, out / "i_gradnorm.png")


def gambar_i_evaluasi(hasil_i, out: Path) -> None:
    kategori = ("Iterasi", "Evaluasi $f$", r"Evaluasi $\nabla f$")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    lebar = 0.38
    for ax, uji in zip(axes, TITIK_AWAL):
        for j, ls in enumerate(("binary", "armijo")):
            r = next(r for u, r in hasil_i if u == uji and r.line_search == ls)
            nilai = (r.iterasi, r.n_f, r.n_g)
            pos = [i + (j - 0.5) * lebar for i in range(len(kategori))]
            bars = ax.bar(pos, nilai, lebar, color=WARNA_LS[ls], label=NAMA_LINE_SEARCH[ls])
            _label_batang(ax, bars)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 1e5)
        ax.set_xticks(range(len(kategori)), kategori)
        ax.set_title(_judul_uji(uji))
        ax.grid(True, axis="y", which="both", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("jumlah (skala log)")
    fig.suptitle("CGM PR+: biaya komputasi binary search dan Armijo", fontsize=11)
    _simpan(fig, out / "i_evaluasi.png")


def gambar_i_alpha(hasil_i, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, uji in zip(axes, TITIK_AWAL):
        for u, r in hasil_i:
            if u != uji:
                continue
            ks = range(len(r.riwayat_alpha))
            ax.semilogy(ks, r.riwayat_alpha, color=WARNA_LS[r.line_search], lw=0.8,
                        label=NAMA_LINE_SEARCH[r.line_search])
            if r.iterasi_restart:
                ax.scatter(r.iterasi_restart, [r.riwayat_alpha[k] for k in r.iterasi_restart],
                           s=4, color="black", zorder=3,
                           label=f"restart {NAMA_LINE_SEARCH[r.line_search]} "
                                 f"({r.restart}/{r.iterasi} iterasi)")
        ax.set_title(_judul_uji(uji))
        ax.set_xlabel("iterasi $k$")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, markerscale=3)
    axes[0].set_ylabel(r"panjang langkah $\alpha_k$")
    fig.suptitle(r"CGM PR+: panjang langkah $\alpha_k$ dan iterasi restart ($d_k \leftarrow -g_k$)",
                 fontsize=11)
    _simpan(fig, out / "i_alpha.png")


def gambar_iii_ringkasan(hasil_iii, line_search: str, out: Path) -> None:
    varian = [(r.algoritma, r.varian) for u, r in hasil_iii if u == 1]
    label = [f"{'CGM' if a == 'CGM' else 'QN'} {v}" for a, v in varian]
    metrik = (
        ("Iterasi", lambda r: r.iterasi, "{:,.0f}"),
        (r"Evaluasi $\nabla f$", lambda r: r.n_g, "{:,.0f}"),
        (r"$\|x_{akhir} - x^*\|_2$", lambda r: r.jarak_ke_min, "{:.1e}"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    lebar = 0.38
    for ax, (judul, ambil, fmt) in zip(axes, metrik):
        for j, uji in enumerate(TITIK_AWAL):
            nilai = [ambil(next(r for u, r in hasil_iii if u == uji and r.varian == v)) for _, v in varian]
            pos = [i + (j - 0.5) * lebar for i in range(len(varian))]
            bars = ax.bar(pos, nilai, lebar, label=f"Uji {uji}",
                          color=("tab:green" if uji == 1 else "tab:purple"))
            _label_batang(ax, bars, fmt)
        ax.set_yscale("log")
        ax.set_xticks(range(len(varian)), label, fontsize=8)
        ax.set_title(judul)
        ax.grid(True, axis="y", which="both", alpha=0.3)
        ax.legend(fontsize=8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 4)
    fig.suptitle(f"Perbandingan empat varian (pencarian langkah: {NAMA_LINE_SEARCH[line_search]})",
                 fontsize=11)
    _simpan(fig, out / "iii_ringkasan.png")


def gambar_iii_konvergensi(hasil_iii, line_search: str, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex="col")
    for kol, uji in enumerate(TITIK_AWAL):
        for u, r in hasil_iii:
            if u != uji:
                continue
            ks = [k + 1 for k in range(len(r.jalur))]  # k + 1 agar bisa skala log
            jarak = [norm2(kurang(x, X_STAR)) for x in r.jalur]
            fval = [rosenbrock(x) for x in r.jalur]
            nama = f"{'CGM' if r.algoritma == 'CGM' else 'QN'} {r.varian} ({r.iterasi} it)"
            gaya = dict(color=WARNA_VARIAN[r.varian], ls=GARIS_VARIAN[r.varian], lw=1.2, label=nama)
            axes[0, kol].loglog(ks, jarak, **gaya)
            axes[1, kol].loglog(ks, fval, **gaya)
        axes[0, kol].set_title(_judul_uji(uji))
        axes[1, kol].set_xlabel("iterasi $k + 1$ (skala log)")
        for baris in range(2):
            axes[baris, kol].grid(True, which="both", alpha=0.3)
            axes[baris, kol].legend(fontsize=7)
    axes[0, 0].set_ylabel(r"$\|x_k - x^*\|_2$")
    axes[1, 0].set_ylabel(r"$f(x_k)$")
    fig.suptitle(f"Jarak ke minimum dan nilai fungsi per iterasi "
                 f"(pencarian langkah: {NAMA_LINE_SEARCH[line_search]})", fontsize=11)
    _simpan(fig, out / "iii_konvergensi.png")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grafik pendukung soal 1(i)-(iv).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    hasil_i = jalankan_uji_i()
    terpilih = pilih_metode(hasil_i)
    hasil_iii = jalankan_uji_iii(terpilih)
    _, terpilih_iv, _ = jalankan_uji_iv(terpilih)

    print(f"Membuat grafik di {out.resolve()}")
    gambar_i_gradnorm(hasil_i, out)
    gambar_i_evaluasi(hasil_i, out)
    gambar_i_alpha(hasil_i, out)
    gambar_iii_ringkasan(hasil_iii, terpilih, out)
    gambar_iii_konvergensi(hasil_iii, terpilih, out)
    gambar_iv_lintasan(terpilih_iv, out)
    gambar_iv_gradnorm(terpilih_iv, out)


if __name__ == "__main__":
    main()