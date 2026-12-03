from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from line_search import NAMA_LINE_SEARCH
from pencarian_langkah import DEFAULT_OUTPUT_DIR
from pencarian_langkah import main as main_i
from perbandingan_varian import main as main_iii
from visualisasi import main as main_iv


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Jalankan soal 1(i)-(iv).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print("=== i_pencarian_langkah.txt ===", flush=True)
    buf = StringIO()
    with redirect_stdout(buf):
        terpilih = main_i(["--output-dir", str(out)])
    (out / "i_pencarian_langkah.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue(), end="")

    print("\n=== iii_perbandingan_varian.txt ===", flush=True)
    buf = StringIO()
    with redirect_stdout(buf):
        main_iii(["--line-search", terpilih, "--output-dir", str(out)])
    (out / "iii_perbandingan_varian.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue(), end="")

    print("\n=== iv_seleksi_uji1.txt ===", flush=True)
    buf = StringIO()
    with redirect_stdout(buf):
        main_iv(["--line-search", terpilih, "--output-dir", str(out)])
    (out / "iv_seleksi_uji1.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue(), end="")

    print(f"\nSelesai. Metode langkah: {NAMA_LINE_SEARCH[terpilih]}. Output: {out.resolve()}")


if __name__ == "__main__":
    main()