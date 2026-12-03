# TK 2 Analisis Numerik, Soal 1 (i)-(iv): Optimisasi Rosenbrock

Program meminimumkan `f(x, y) = 100(y - x^2)^2 + (1 - x)^2` dengan Conjugate
Gradient Method (CGM) dan Quasi-Newton dari titik awal uji 1 `(-1.2, 1)` dan
uji 2 `(3, -2)`. Iterasi berhenti saat `||grad f(x_k)||_2 <= 1e-6` atau setelah
10.000 iterasi.

## Kepatuhan terhadap petunjuk nomor 3

Perhitungan tidak memakai pustaka eksternal sama sekali, termasuk NumPy dan
SciPy. Kode perhitungan hanya mengimpor modul standar Python (`math`,
`dataclasses`, `argparse`, `csv`, `pathlib`, `io`, `contextlib`,
`collections.abc`) untuk aritmetika skalar, argumen baris perintah, dan
penulisan file. Pustaka eksternal (`matplotlib` dan `numpy`) hanya dipakai di
`grafik.py` dan fungsi plotting `visualisasi.py` untuk menggambar kontur dan
grafik hasil yang sudah dihitung.

Semua algoritma diimplementasikan sendiri dengan loop Python:

- operasi vektor dan matriks (dot product, norma, perkalian matriks-vektor,
  perkalian matriks, outer product, transpose) di `helper.py`;
- penyelesaian sistem persamaan linear `B_k d_k = -g_k` dengan eliminasi Gauss
  berpivot parsial dan substitusi mundur (`helper.gauss_partial_pivot_solve`).
  Invers matriks tidak pernah dibentuk;
- binary search dan Armijo backtracking (`line_search.py`);
- rumus beta CGM serta pembaruan BFGS dan DFP (`optimizers.py`).

Pemeriksaan cepat: `Select-String -Path tk2/1/*.py -Pattern "numpy|scipy|linalg"`
(PowerShell) atau `grep -nE "numpy|scipy|linalg" tk2/1/*.py` (Linux/macOS)
tidak menemukan import pustaka aljabar linear pada modul perhitungan.

## Isi paket kode

| File | Fungsi |
|---|---|
| `helper.py` | Operasi vektor/matriks buatan sendiri dan eliminasi Gauss berpivot parsial dengan substitusi mundur. |
| `rosenbrock.py` | f, grad f, penghitung evaluasi f dan grad f, titik awal, toleransi, dan batas iterasi. |
| `line_search.py` | Binary search pada `phi'(alpha)` dan Armijo backtracking. |
| `optimizers.py` | CGM (FR, PR+), Quasi-Newton (BFGS, DFP), dan loop optimisasi. |
| `pencarian_langkah.py` | Butir (i): CGM PR+ dengan kedua metode langkah, tabel hasil, dan pemilihan metode. |
| `perbandingan_varian.py` | Butir (ii)-(iii): empat varian pada kedua titik awal dan tabel perbandingan. |
| `visualisasi.py` | Butir (iv): evaluasi kesetaraan akurasi, seleksi varian Uji 1, plot lintasan kontur log, dan kurva norma gradien. |
| `run_all.py` | Menjalankan (i), (iii), lalu (iv), kemudian menyimpan keluaran teks dan CSV ke `output/`. |
| `grafik.py` | Grafik pendukung laporan untuk butir (i), (iii), dan (iv). |
| `requirements.txt` | Matplotlib dan NumPy, hanya untuk pembuatan grafik. |

## Persiapan

Gunakan Python 3.10 atau lebih baru (diuji dengan Python 3.12.5 di Windows).
Skrip perhitungan tidak memerlukan paket apa pun. Untuk membuat grafik, pasang
dependensi pada `requirements.txt` dari folder yang berisi `tk2/`:

```bash
python -m pip install -r tk2/1/requirements.txt
```

Di Windows, `python` dapat diganti `py`; di Linux/macOS gunakan `python3` bila
perlu. Pakai interpreter yang sama untuk instalasi dan menjalankan program.

## Menjalankan

Dari folder yang berisi `tk2/`, jalankan semua butir sekaligus (disarankan):

```bash
python -B tk2/1/run_all.py
```

Program selesai dalam beberapa detik. Opsi `-B` mencegah pembuatan folder
`__pycache__`. Skrip mencari modulnya sendiri, sehingga perintah juga dapat
dijalankan dari dalam `tk2/1` (`python -B run_all.py`).

Per butir:

```bash
python -B tk2/1/pencarian_langkah.py                          # butir (i)
python -B tk2/1/perbandingan_varian.py                        # butir (ii)-(iii), metode langkah dari (i)
python -B tk2/1/perbandingan_varian.py --line-search armijo   # paksa metode langkah tertentu
python -B tk2/1/visualisasi.py                                # butir (iv), seleksi varian Uji 1 dan grafik (iv)
```

Pilihan `--line-search` adalah `auto` (default, memakai hasil butir i),
`binary`, atau `armijo`. Semua skrip menerima `--output-dir PATH`.

Grafik lengkap butir (i), (iii), dan (iv) (memerlukan Matplotlib dan NumPy):

```bash
python -B tk2/1/grafik.py
```

`grafik.py` menjalankan ulang perhitungan butir (i), (iii), dan (iv) sendiri,
sehingga tidak bergantung pada `run_all.py`.

## Keluaran

Folder `tk2/1/output/` dibuat otomatis. Menjalankan ulang program akan menimpa
file dengan nama yang sama.

| File | Isi |
|---|---|
| `i_pencarian_langkah.txt` | Tabel "Hasil Uji Metode Pencarian Langkah", ringkasan, dan metode terpilih. |
| `i_pencarian_langkah.csv` | Data tabel (i) dengan presisi penuh, ditambah titik akhir, status, dan jumlah restart. |
| `iii_perbandingan_varian.txt` | Tabel "Hasil Uji Varian CGM dan Quasi-Newton" serta jumlah evaluasi tiap varian. |
| `iii_perbandingan_varian.csv` | Data tabel (iii) dengan presisi penuh, ditambah jumlah evaluasi, restart, dan pembaruan B yang dilewati. |
| `iv_seleksi_uji1.txt` | Ringkasan evaluasi kesetaraan akurasi dan alasan pemilihan varian Uji 1. |
| `iv_seleksi_uji1.csv` | Data seleksi varian Uji 1 (CGM PR+ dan QN BFGS) dengan presisi penuh. |
| `i_gradnorm.png` | `||grad f(x_k)||_2` per iterasi, CGM PR+ dengan binary search dan Armijo. |
| `i_evaluasi.png` | Iterasi, evaluasi f, dan evaluasi grad f untuk kedua metode langkah. |
| `i_alpha.png` | Panjang langkah `alpha_k` per iterasi dan iterasi restart pada Armijo. |
| `iii_ringkasan.png` | Iterasi, evaluasi grad f, dan `||x - x*||_2` akhir keempat varian. |
| `iii_konvergensi.png` | `||x_k - x*||_2` dan `f(x_k)` per iterasi untuk keempat varian. |
| `iv_lintasan.png` | Lintasan `x_k` pada kontur Rosenbrock berskala logaritmik untuk CGM PR+ dan QN BFGS pada Uji 1. |
| `iv_gradnorm.png` | Norma gradien `||grad f(x_k)||_2` (skala log) terhadap iterasi `k` untuk kedua varian terpilih Uji 1. |

`pencarian_langkah.py`, `perbandingan_varian.py`, dan `visualisasi.py` yang
dijalankan sendiri mencetak tabel ke terminal dan menyimpan file CSV. File
`.txt` dibuat oleh `run_all.py`.

## Rincian metode

### Butir (i): pencarian langkah

Varian CGM yang diuji adalah Polak-Ribiere+ (PR+).

- **Binary search.** Bracketing dimulai dari `a = 0` (`phi'(0) = g_k^T d_k < 0`)
  dan `b = 1`. Selama `phi'(b) < 0`, program mengisi `a <- b` lalu menggandakan
  `b`, sampai diperoleh `phi'(a) < 0 < phi'(b)`. Interval kemudian dibagi dua
  sampai `b - a < 1e-6`, dan titik tengahnya dipakai sebagai `alpha_k`. Nilai
  `phi'` yang tidak hingga akibat overflow diperlakukan sebagai `phi' > 0`.
  Metode ini hanya memakai evaluasi gradien.
- **Armijo.** Mulai dari `alpha = 1`. Selama
  `f(x_k + alpha d_k) > f(x_k) + 1e-4 alpha g_k^T d_k`, program mengganti
  `alpha <- 0.5 alpha` (paling banyak 60 kali). Metode ini hanya memakai
  evaluasi fungsi.

Setiap pemanggilan f dan grad f dihitung, termasuk evaluasi di titik awal dan
gradien di titik baru setiap iterasi. Binary search tidak pernah membutuhkan f
selama iterasi, sehingga evaluasi f-nya hanya 1, yaitu f akhir untuk tabel.

Metode langkah dipilih secara leksikografis atas kedua titik awal:
(1) jumlah uji yang konvergen terbanyak, (2) total evaluasi f + grad f paling
sedikit, (3) total iterasi paling sedikit, (4) `||grad f||_2` akhir terbesar
paling kecil. Pada hasil acuan, binary search terpilih (1.486 evaluasi dan
67 iterasi, dibandingkan 23.924 evaluasi dan 2.185 iterasi untuk Armijo).

### Butir (ii): varian

Notasi: `g_k = grad f(x_k)`, `s_k = x_{k+1} - x_k`, `y_k = g_{k+1} - g_k`.

| Algoritma | Varian | Rumus |
|---|---|---|
| CGM | FR (Fletcher-Reeves) | `beta_k = (g_{k+1}^T g_{k+1}) / (g_k^T g_k)` |
| CGM | PR+ (Polak-Ribiere+) | `beta_k = max(0, g_{k+1}^T y_k / (g_k^T g_k))` |
| Quasi-Newton | BFGS | `B+ = B - (B s)(B s)^T / (s^T B s) + y y^T / (y^T s)` |
| Quasi-Newton | DFP | `B+ = (I - rho y s^T) B (I - rho s y^T) + rho y y^T`, `rho = 1/(y^T s)` |

CGM memakai `d_0 = -g_0` dan `d_{k+1} = -g_{k+1} + beta_k d_k`. Quasi-Newton
memakai `B_0 = I` dan arah `d_k = -B_k^{-1} g_k`, yang dihitung dengan
menyelesaikan `B_k d_k = -g_k` lewat eliminasi Gauss berpivot parsial dan
substitusi mundur.

Ada dua pengaman, dan setiap kali dipakai tercatat di CSV:

- **Restart.** Jika `g_k^T d_k >= 0`, arah diganti `-g_k`. Untuk Quasi-Newton,
  `B_k` juga diatur ulang menjadi `I`. Pada tabel butir (iii), restart hanya
  terjadi 6 kali, semuanya pada CGM FR uji 2. Pada butir (i), CGM PR+ dengan
  Armijo di-restart pada 986 dari 1124 iterasi (uji 1) dan 919 dari 1061
  iterasi (uji 2).
- **Lewati pembaruan B.** Jika `y^T s <= 1e-12 ||s|| ||y||`, pembaruan B
  dilewati agar B tetap definit positif. Pada hasil acuan, hal ini tidak
  pernah terjadi.

### Butir (iii) dan (iv): tabel perbandingan serta visualisasi Uji 1

Tabel butir (iii) memuat x akhir, f akhir, `||grad f||_2` akhir, `||x - x*||_2`
dengan `x* = (1, 1)`, dan jumlah iterasi. Satu iterasi adalah satu pembaruan
`x_{k+1} = x_k + alpha_k d_k`.

Pada butir (iv), satu varian terbaik dipilih untuk tiap algoritma pada Uji 1
`x_0 = (-1.2, 1)`. Dua varian dinilai setara akurasinya apabila sama-sama
konvergen dan selisih relatif `||x_akhir - x*||_2` maupun `f_akhir` tidak
melebihi 5%. Pada CGM, PR+ terpilih karena galat akhirnya jauh lebih kecil
(`6.8424e-10` vs `3.1134e-07`) dengan iterasi lebih sedikit (`34` vs `35`).
Pada Quasi-Newton, BFGS dan DFP setara secara akurasi (selisih relatif
`0.076%`) dan iterasi (`13` iterasi), sehingga BFGS dipilih berdasarkan jumlah
evaluasi gradien yang lebih sedikit (`308` vs `352`).

## Hasil acuan

Hasil berikut berasal dari Python 3.12.5 di Windows. Program deterministik dan
hanya memakai aritmetika float Python (IEEE 754 double), sehingga menjalankan
ulang menghasilkan angka yang sama.

CGM FR pada uji 2 sangat sensitif terhadap pembulatan. Perubahan urutan operasi
floating point (misalnya kalau dot product dihitung dengan NumPy) dapat
mengubah jumlah iterasinya dari ribuan ke ribuan yang lain, sedangkan varian
lain hanya berubah di digit terakhir.

Butir (i), CGM PR+:

| Uji | Metode | Iterasi | Eval f | Eval grad f | f akhir | `\|\|grad f\|\|_2` akhir |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Binary search | 34 | 1 | 752 | 4.8308e-18 | 9.7436e-08 |
| 1 | Armijo | 1124 | 11188 | 1125 | 4.6133e-14 | 9.6119e-07 |
| 2 | Binary search | 33 | 1 | 732 | 7.8953e-18 | 1.3324e-08 |
| 2 | Armijo | 1061 | 10549 | 1062 | 3.3676e-13 | 9.5096e-07 |

Butir (iii), memakai binary search:

| Uji | Algoritma | Varian | x akhir | f akhir | `\|\|grad f\|\|_2` | `\|\|x - x*\|\|_2` | Iterasi |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | CGM | FR | (1.0000001388, 1.0000002787) | 1.9378e-14 | 2.4534e-07 | 3.1134e-07 | 35 |
| 1 | CGM | PR+ | (0.9999999996, 0.9999999994) | 4.8308e-18 | 9.7436e-08 | 6.8424e-10 | 34 |
| 1 | Quasi-Newton | BFGS | (0.9999999882, 0.9999999778) | 3.0027e-16 | 5.9037e-07 | 2.5160e-08 | 13 |
| 1 | Quasi-Newton | DFP | (0.9999999883, 0.9999999778) | 2.9970e-16 | 5.8973e-07 | 2.5141e-08 | 13 |
| 2 | CGM | FR | (1.0000000759, 1.0000001526) | 5.8323e-15 | 2.5483e-07 | 1.7046e-07 | 3938 |
| 2 | CGM | PR+ | (1.0000000028, 1.0000000056) | 7.8953e-18 | 1.3324e-08 | 6.2539e-09 | 33 |
| 2 | Quasi-Newton | BFGS | (1.0000000001, 1.0000000003) | 2.4465e-19 | 2.0814e-08 | 3.7768e-10 | 40 |
| 2 | Quasi-Newton | DFP | (1.0000000003, 1.0000000007) | 1.0460e-18 | 4.3297e-08 | 7.4403e-10 | 40 |

## Jika program gagal dijalankan

- **`ModuleNotFoundError` untuk `helper`, `rosenbrock`, `line_search`, atau
  `optimizers`**: pastikan seluruh file Python berada bersama di
  folder `tk2/1`.
- **`ModuleNotFoundError: matplotlib` atau `numpy`** saat menjalankan `grafik.py`
  atau `visualisasi.py`: pasang `requirements.txt` dengan interpreter yang sama.
  Skrip perhitungan lain tetap berjalan tanpa paket eksternal.
- **`SyntaxError` atau `TypeError` pada anotasi tipe**: gunakan Python 3.10
  atau lebih baru.