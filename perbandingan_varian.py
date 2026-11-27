from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

from line_search import NAMA_LINE_SEARCH
from optimizers import HasilOptimisasi, minimize
from pencarian_langkah import DEFAULT_OUTPUT_DIR, jalankan_uji_i, pilih_metode
from rosenbrock import TITIK_AWAL

VARIAN = (
    ("CGM", "FR"),
    ("CGM", "PR+"),
    ("Quasi-Newton", "BFGS"),
    ("Quasi-Newton", "DFP"),
)


def jalankan_uji_iii(line_search: str) -> list[tuple[int, HasilOptimisasi]]:
    hasil = []
    for uji, x0 in TITIK_AWAL.items():
        for algoritma, varian in VARIAN:
            hasil.append((uji, minimize(algoritma, varian, line_search, x0)))
    return hasil


def tulis_csv(hasil: list[tuple[int, HasilOptimisasi]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "uji", "x0", "algoritma", "varian", "metode_langkah", "x_akhir", "y_akhir",
            "f_akhir", "grad_norm_akhir", "jarak_ke_x_star", "iterasi", "evaluasi_f",
            "evaluasi_grad", "status", "restart", "skip_update_B",
        ])
        for uji, r in hasil:
            w.writerow([
                uji, f"({r.x0[0]:g}, {r.x0[1]:g})", r.algoritma, r.varian,
                NAMA_LINE_SEARCH[r.line_search], f"{r.x[0]:.16e}", f"{r.x[1]:.16e}",
                f"{r.f:.16e}", f"{r.grad_norm:.16e}", f"{r.jarak_ke_min:.16e}",
                r.iterasi, r.n_f, r.n_g, r.status, r.restart, r.skip,
            ])


def cetak(hasil: list[tuple[int, HasilOptimisasi]], line_search: str) -> None:
    print("Soal 1(iii) - Hasil Uji Varian CGM dan Quasi-Newton")
    print(f"Metode pencarian langkah: {NAMA_LINE_SEARCH[line_search]}; x* = (1, 1)")
    print()
    header = (
        f"{'Uji':>3}  {'Algoritma':<12} {'Varian':<6} {'x akhir':<34} {'f akhir':>11} "
        f"{'||grad||_2':>11} {'||x-x*||_2':>11} {'Iterasi':>7}  Status"
    )
    print(header)
    print("-" * len(header))
    for uji, r in hasil:
        xs = f"({r.x[0]:.10f}, {r.x[1]:.10f})"
        print(
            f"{uji:>3}  {r.algoritma:<12} {r.varian:<6} {xs:<34} {r.f:>11.4e} "
            f"{r.grad_norm:>11.4e} {r.jarak_ke_min:>11.4e} {r.iterasi:>7}  {r.status}"
        )
    print()
    print("Informasi tambahan (tidak diminta di tabel, berguna untuk analisis):")
    for uji, r in hasil:
        print(
            f"  Uji {uji} {r.algoritma:<12} {r.varian:<5} eval f = {r.n_f:>6}, eval grad = {r.n_g:>6}, "
            f"restart arah = {r.restart}, skip update B = {r.skip}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Soal 1(ii)-(iii): perbandingan empat varian.")
    parser.add_argument(
        "--line-search", choices=("auto", "binary", "armijo"), default="auto",
        help="auto = pakai metode yang terpilih pada butir (i)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    line_search = args.line_search
    if line_search == "auto":
        line_search = pilih_metode(jalankan_uji_i())
        print(f"(--line-search auto) metode dari butir (i): {NAMA_LINE_SEARCH[line_search]}\n")

    hasil = jalankan_uji_iii(line_search)
    cetak(hasil, line_search)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "iii_perbandingan_varian.csv"
    tulis_csv(hasil, path)
    print(f"\nCSV: {path}")


if __name__ == "__main__":
    main()
