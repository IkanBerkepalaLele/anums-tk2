from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

from line_search import NAMA_LINE_SEARCH
from optimizers import HasilOptimisasi, minimize
from rosenbrock import TITIK_AWAL

VARIAN_CGM_UJI_I = "PR+"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def jalankan_uji_i(varian: str = VARIAN_CGM_UJI_I) -> list[tuple[int, HasilOptimisasi]]:
    hasil = []
    for uji, x0 in TITIK_AWAL.items():
        for ls in ("binary", "armijo"):
            hasil.append((uji, minimize("CGM", varian, ls, x0)))
    return hasil


def skor(hasil: list[tuple[int, HasilOptimisasi]], ls: str) -> tuple:
    rs = [r for _, r in hasil if r.line_search == ls]
    return (
        -sum(r.konvergen for r in rs),
        sum(r.n_f + r.n_g for r in rs),
        sum(r.iterasi for r in rs),
        max(r.grad_norm for r in rs),
    )


def pilih_metode(hasil: list[tuple[int, HasilOptimisasi]]) -> str:
    return min(("binary", "armijo"), key=lambda ls: skor(hasil, ls))


def tulis_csv(hasil: list[tuple[int, HasilOptimisasi]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "uji", "x0", "algoritma", "varian", "metode", "iterasi", "evaluasi_f",
            "evaluasi_grad", "f_akhir", "grad_norm_akhir", "x_akhir", "y_akhir",
            "status", "restart",
        ])
        for uji, r in hasil:
            w.writerow([
                uji, f"({r.x0[0]:g}, {r.x0[1]:g})", r.algoritma, r.varian,
                NAMA_LINE_SEARCH[r.line_search], r.iterasi, r.n_f, r.n_g,
                f"{r.f:.16e}", f"{r.grad_norm:.16e}", f"{r.x[0]:.16e}",
                f"{r.x[1]:.16e}", r.status, r.restart,
            ])


def cetak(hasil: list[tuple[int, HasilOptimisasi]], terpilih: str) -> None:
    print("Soal 1(i) - Hasil Uji Metode Pencarian Langkah")
    print(f"Varian CGM: {VARIAN_CGM_UJI_I}; berhenti saat ||grad f||_2 <= 1e-6 atau 10000 iterasi")
    print("Binary search: lebar interval < 1e-6. Armijo: alpha0 = 1, c1 = 1e-4, alpha <- 0.5 alpha.")
    print()
    header = f"{'Uji':>3}  {'Metode':<13} {'Iterasi':>7} {'Eval f':>7} {'Eval grad':>9} {'f akhir':>12} {'||grad||_2':>12}  Status"
    print(header)
    print("-" * len(header))
    for uji, r in hasil:
        print(
            f"{uji:>3}  {NAMA_LINE_SEARCH[r.line_search]:<13} {r.iterasi:>7} {r.n_f:>7} "
            f"{r.n_g:>9} {r.f:>12.4e} {r.grad_norm:>12.4e}  {r.status}"
        )
    print()
    print("Ringkasan per metode (jumlah atas kedua titik awal):")
    for ls in ("binary", "armijo"):
        neg_konv, total_eval, total_it, g_max = skor(hasil, ls)
        print(
            f"  {NAMA_LINE_SEARCH[ls]:<13} konvergen {-neg_konv}/2, total evaluasi f+grad = {total_eval}, "
            f"total iterasi = {total_it}, ||grad||_2 akhir terbesar = {g_max:.4e}"
        )
    print()
    print("Aturan pemilihan: (1) uji konvergen terbanyak, (2) total evaluasi f+grad paling sedikit,")
    print("(3) total iterasi paling sedikit, (4) ||grad||_2 akhir terbesar paling kecil.")
    print(f"Metode terpilih untuk (ii) dan (iii): {NAMA_LINE_SEARCH[terpilih]}")


def main(argv: Sequence[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Soal 1(i): binary search vs Armijo pada CGM PR+.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    hasil = jalankan_uji_i()
    terpilih = pilih_metode(hasil)
    cetak(hasil, terpilih)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "i_pencarian_langkah.csv"
    tulis_csv(hasil, path)
    print(f"\nCSV: {path}")
    return terpilih


if __name__ == "__main__":
    main()
