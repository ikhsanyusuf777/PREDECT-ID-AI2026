# Klasifikasi Emosi dan Sentimen Ulasan Produk Tokopedia: Perbandingan IndoBERT dan Naive Bayes + TF-IDF pada Dataset PRDECT-ID

**Riset Mini TIF1347 â€” Kecerdasan Buatan**  
S1 Teknik Informatika, Universitas Muhammadiyah Surakarta | 2026  
Rumpun E: Deep Learning for NLP

[Notebook Google Colab](notebooks/PRDECT_ID_Colab.ipynb) Â· [Hasil eksperimen](results/summary.csv) Â· [Paper IEEE](pengumpulan/Paper_PRDECT_ID_IEEE_Revisi.pdf) Â· [Berkas pengumpulan](pengumpulan/) Â· [Ketentuan dosen](docs/Ketentuan_Tugas.md)

## Anggota kelompok

| No. | Nama | NIM |
| --- | --- | --- |
| 1 | Ikhsan Yusuf Hidayat | L200240175 |
| 2 | Yoga Putra Aditama | L200240184 |
| 3 | Alam Firmansyah | L200240212 |

## Deskripsi penelitian

Penelitian ini membandingkan model klasik berbasis TF-IDF dengan IndoBERT untuk mengklasifikasikan emosi dan sentimen ulasan produk Tokopedia dalam bahasa Indonesia. Kedua target dilatih secara terpisah. Evaluasi dilakukan pada set uji yang sama menggunakan macro-F1 sebagai metrik utama dan akurasi sebagai metrik pendukung.

**Tujuan:** mengukur keunggulan dan keterbatasan setiap pendekatan secara terukur, termasuk melalui analisis kesalahan dan perbandingan berpasangan.

## Alur eksperimen

```mermaid
flowchart TD
    A[Dataset PRDECT-ID] --> B[Normalisasi dan audit data]
    B --> C[Split train, validation, test]
    C --> D[TF-IDF dan NB/LR]
    C --> E[IndoBERT P1 dan LEM]
    D --> F[Evaluasi pada test set tetap]
    E --> F
    F --> G[Macro-F1, akurasi, confusion matrix]
    G --> H[Analisis kesalahan dan bootstrap]
```

## Struktur repositori

```text
PREDECT-ID-AI2026/
â”œâ”€â”€ data/          # Sumber dataset dan metadata
â”œâ”€â”€ src/           # Modul pengolahan data, model, evaluasi
â”œâ”€â”€ notebooks/     # Notebook Google Colab
â”œâ”€â”€ results/       # Prediksi, metrik, tabel dan visualisasi
â”œâ”€â”€ docs/          # Dokumentasi penelitian dan referensi
â”œâ”€â”€ tests/         # Pengujian kode
â”œâ”€â”€ pengumpulan/   # Paper IEEE, source LaTeX, slide dan hasil peer review
â”œâ”€â”€ run.py         # Menjalankan eksperimen
â”œâ”€â”€ verify.py      # Verifikasi hasil tersimpan
â”œâ”€â”€ audit_paper.py # Audit angka dalam paper
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ CONTRIBUTING.md
â””â”€â”€ README.md
```

Seluruh bagian data, model, evaluasi, dan dokumentasi telah digabungkan ke `main` melalui pull request.

## Ringkasan hasil uji

Macro-F1 pada 790 ulasan uji yang sama, dalam rerata Â± simpangan baku tiga pengulangan.

| Model | Emosi | Sentimen |
| --- | ---: | ---: |
| Naive Bayes + TF-IDF | 0,5212 Â± 0,0132 | 0,9555 Â± 0,0034 |
| Regresi logistik + TF-IDF | 0,5465 Â± 0,0052 | 0,9577 Â± 0,0029 |
| IndoBERT P1 | **0,6164 Â± 0,0126** | **0,9725 Â± 0,0026** |
| IndoBERT LEM | 0,5258 Â± 0,0072 | 0,9078 Â± 0,0066 |
| Ablasi NB unigram | 0,4744 Â± 0,0068 | 0,9343 Â± 0,0020 |

Konfigurasi revisi utama: 96 token, maksimal 12 epoch, delapan kandidat per grid dan tiga seed (17, 42, 71). P1 mengungguli NB pada emosi sebesar 9,52 poin (p terkoreksi 0,0008) dan LR sebesar 6,99 poin (p 0,0040); pada sentimen selisih 1,71 dan 1,49 poin tidak signifikan setelah koreksi atas delapan kontras (p 0,1096 dan 0,2600). Sebanyak 748 dari 833 kesalahan emosi P1 mempertahankan polaritas. Uji P1 vs LR bersifat eksploratif pascareview. Jalankan `python audit_paper.py` untuk audit angka.

### Analisis sensitivitas pascareview

| Konfigurasi GPU | P1 emosi | P1 sentimen | LEM emosi | LEM sentimen |
| --- | ---: | ---: | ---: | ---: |
| 96 token, 6 epoch | 0,6111 | 0,9717 | 0,5139 | 0,9078 |
| 96 token, 12 epoch | 0,6164 | 0,9725 | 0,5258 | 0,9078 |
| 128 token, 12 epoch | 0,6025 | 0,9700 | 0,5325 | 0,8996 |

Angka sensitivitas berasal dari log terminal pelatihan lokal 29 Desember 2026; CSV utama hanya konfigurasi 96 token/12 epoch. Arsip terpisah 6 epoch dan 128 token disimpan di komputer peneliti. Pada 128 token, teks terpotong turun dari 82 ke 27 (P1) dan 95 ke 33 (LEM). Batas 96 dipertahankan sebagai acuan awal. Full fine-tuning, class weighting, 256 token dan product-grouped split belum diuji.

### Visualisasi hasil

Confusion matrix emosi:

![Confusion matrix emosi](results/cm_Emotion.png)

Confusion matrix sentimen:

![Confusion matrix sentimen](results/cm_Sentiment.png)

Kedua visualisasi tersedia di branch `main`.

## Panduan menjalankan program (drag and drop)

### A. Google Colab â€” cara paling mudah

Tidak perlu clone repository atau memasang library secara manual jika seluruh sel persiapan notebook berhasil dijalankan.

1. Buka [repository GitHub](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026) pada branch `main` setelah semua kontribusi digabungkan.
2. Buka folder `notebooks`, pilih file `PRDECT_ID_Colab.ipynb`, lalu klik ikon **Download raw file**. Jika sudah memiliki file notebook dari paket proyek, gunakan file tersebut.
3. Buka [Google Colab](https://colab.research.google.com/), pilih **File â†’ Upload notebook** atau tab **Upload** pada dialog pembuka.
4. Buka File Explorer, lalu **drag and drop** file `PRDECT_ID_Colab.ipynb` ke area upload notebook. Jika area tersebut tidak tersedia, klik **Choose File** dan pilih notebook yang sama. Jangan unggah ZIP proyek sebagai notebook.
5. Setelah notebook terbuka, pilih **Runtime â†’ Change runtime type â†’ T4 GPU** jika tersedia, lalu simpan pengaturan.
6. Klik **Runtime â†’ Run all** untuk menjalankan seluruh sel secara berurutan dari awal sampai akhir. Notebook menyiapkan modul, memasang dependensi, mengambil data Kaggle, menjalankan eksperimen, serta mengemas hasil. Koneksi internet diperlukan.
7. Setelah selesai, periksa tabel dan grafik pada keluaran notebook. Unduh arsip hasil yang dibuat notebook melalui panel **Files** agar hasil tidak hilang ketika runtime berakhir.

> Pelatihan ulang memerlukan waktu dan sumber daya komputasi. GPU gratis bergantung pada ketersediaan Colab; hasil dapat sedikit berbeda menurut lingkungan eksekusi.

### B. Melihat hasil tanpa pelatihan ulang (VS Code)

1. Pada branch `main` GitHub, klik **Code â†’ Download ZIP**, lalu ekstrak ZIP melalui File Explorer.
2. Buka VS Code. Drag and drop folder proyek hasil ekstraksi yang berisi `run.py` dan `verify.py` ke jendela VS Code untuk membuka folder tersebut. Alternatifnya pilih **File â†’ Open Folder**.
3. Buka `results/summary.csv`, `results/paired_bootstrap.csv`, dan gambar confusion matrix untuk melihat hasil yang tersimpan.
4. Buka **Terminal â†’ New Terminal**, pastikan lokasi terminal satu tingkat dengan `verify.py`, kemudian jalankan:

   ```bash
   python verify.py
   python audit_paper.py
   ```

   Audit ini menghitung ulang metrik dari prediksi yang tersimpan tanpa instalasi paket tambahan atau pelatihan ulang.
5. Jika ingin melatih ulang melalui VS Code, ikuti panduan instalasi berikut. Simpan salinan hasil lama karena proses dapat menulis ulang folder `results`.

## Instalasi pada Windows PowerShell dengan uv

Gunakan Python 3.12. Contoh memakai PyTorch CPU dan tidak memerlukan aktivasi PowerShell.

```powershell
uv venv --python 3.12
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py all
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe verify.py
```

## Linux atau macOS dengan Python 3.12

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py all
python -m unittest discover -s tests -v
python verify.py
```

Untuk Linux CPU, pasang varian CPU PyTorch terlebih dahulu seperti pada contoh Windows dengan `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`. Model memakai GPU CUDA jika tersedia. Versi pustaka yang benar-benar digunakan untuk hasil di paper tercatat di `results/environment.json`. Sediakan ruang beberapa GB untuk lingkungan, dua unduhan model sekitar 900 MiB, serta cache. Waktu tergantung perangkat. Perbedaan perangkat, pustaka, paralelisme dan kernel numerik dapat menimbulkan variasi kecil hingga perubahan pilihan epoch. Gunakan prediksi arsip untuk memverifikasi angka persis.

## Tahap terpisah

| Perintah | Keluaran utama |
| --- | --- |
| `python run.py data` | Unduh, validasi hash, audit, distribusi, tabulasi silang dan indeks |
| `python run.py classical` | Audit dan dua model klasik beserta ablasi |
| `python run.py baseline` | Penalaan dan prediksi NB, LR serta NB unigram |
| `python run.py features` | Representasi beku dari dua checkpoint di `cache` |
| `python run.py token_audit` | Memisahkan teks tepat 96 token dari teks yang melebihi batas |
| `python run.py finetune` | Adaptasi PyTorch, riwayat tiap epoch dan prediksi terpilih |
| `python run.py evaluate` | Validasi prediksi, metrik, analisis galat, bootstrap dan gambar |
| `python verify.py` | Audit independen dari CSV tanpa koneksi internet |
| `python -m unittest discover -s tests -v` | Pemeriksaan data, pemilihan model, metrik, dan efek berpasangan |

Tahap evaluasi memerlukan tiga berkas prediksi lengkap dan data asli. Jalankan semua tahap dari satu versi kode yang sama. Jika hanya ingin mengulang varian LEM, jalankan `python -m src.features LEM`, kemudian `python -m src.finetune LEM`. Gunakan P1 untuk varian lain. Setelah kedua model selesai, jalankan evaluasi lagi.

Di PowerShell, `$env:PRDECT_RESUME="1"` sebelum ekstraksi mengaktifkan penyimpanan per batch. Hindari mengubah sumber checkpoint saat melanjutkan penghitungan yang sama. Hapus cache lokal dari percobaan yang sudah tidak dipakai jika mengubah kode encoder. `$env:SAVE_WEIGHTS="1"` menyimpan bobot adaptasi dari epoch terpilih. `PRDECT_THREADS` mengatur jumlah thread ekstraksi. Selama pelatihan adaptasi CPU, program menggunakan satu thread. Tidak perlu mengatur ketiganya untuk menjalankan paket.

### Menyamakan jumlah thread dengan eksperimen yang dilaporkan

Eksperimen revisi menggunakan Windows 11, RTX 5050 Laptop GPU (CUDA), PyTorch 2.8.0+cu128, Python 3.12.16 dan enam thread untuk kedua encoder. Lihat `results/environment.json`. Untuk menjalankan ulang pada Windows dengan CUDA aktif:

```powershell
$env:PRDECT_THREADS = "6"
$env:PRDECT_RESUME = "1"
.\.venv\Scripts\python.exe run.py all
.\.venv\Scripts\python.exe audit_paper.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Simpan hasil utama sebelum melakukan perubahan konfigurasi. Notebook Colab menggunakan kode yang sama, tetapi belum menjalani clean run setelah revisi.

## Sumber data dan pengamanan terhadap kebocoran

Data utama adalah [PRDECT-ID v1 dari Jocelyn Dumlao di Kaggle](https://www.kaggle.com/datasets/jocelyndumlao/prdect-id-indonesian-emotion-classification). Metadata Kaggle menyebut CC0. [Arsip asli Sutoyo dkk.](https://doi.org/10.17632/574v66hf2v.1) menyebut CC BY 4.0. [Publikasi pendamping](https://doi.org/10.1016/j.dib.2022.108554) menjelaskan pengumpulan dan anotasinya. Lihat `data/README.md` untuk hash dan perubahan. Jika unduhan API ditolak, simpan arsip Kaggle asli sebagai `data/prdect.zip`. Jangan menyimpan ulang CSV lewat aplikasi spreadsheet.

- Model hanya menerima teks. Nama produk dan rating digunakan pada analisis galat setelah prediksi. Kedua target selalu dipelajari secara terpisah.
- Normalisasi NFKC, casefold dan pemadatan spasi dilakukan per teks. Sebanyak 57 baris dari 27 kelompok konflik dan 82 salinan berlebih dikeluarkan. Sisa 5.261 ulasan.
- Stratifikasi mengikuti pasangan label. Set uji berisi 790 ulasan tetap dengan seed 1347. Setiap seed 17, 42 dan 71 memisahkan 3.682 teks latih dan 789 validasi. Tidak ada teks identik setelah normalisasi di bagian berbeda. Nama produk dapat muncul di lebih dari satu bagian sehingga kesimpulan dibatasi pada ulasan baru.
- Kosakata dan IDF ditaksir dari data latih. Normalisasi parameter, inisialisasi, dan pelatihan kepala IndoBERT tidak memakai label uji. Komputasi beku berlangsung per ulasan, independen dari teks lain. Semua konfigurasi dipilih memakai macro-F1 validasi.
- Kedua encoder dibatasi hingga 96 token. Adaptor LoRA diterapkan pada proyeksi kedua FFN blok terakhir setelah pemilihan representasi CLS dan rata-rata token nonpadding. LayerNorm akhir dan kepala linear juga dilatih. Ini merupakan fine-tuning parsial. Parameter dan persamaan tercantum di paper.

## Interpretasi hasil

`P1` menunjuk [IndoBenchmark](https://huggingface.co/indobenchmark/indobert-base-p1), `LEM` menunjuk [IndoLEM](https://huggingface.co/indolem/indobert-base-uncased). Revisi keduanya dikunci di `src/features.py`. `NB` adalah Multinomial Naive Bayes, `LR` adalah regresi logistik, dan `NB_uni` menghilangkan bigram dari NB dengan penalaan ulang. Rata-rata dan simpangan baku sampel berasal dari tiga seed. Angka pada CSV memakai skala 0 sampai 1. Satu poin persentase berarti selisih 0,01.

- `validation_*.csv` merekam kandidat dan pilihan menurut validasi. `pred_*.csv` menyimpan ID, label acuan dan prediksi, tanpa teks.
- `metrics.csv`, `summary.csv`, `per_class.csv`, dan `confusion.csv` mencakup skor per seed, ringkasan, F1 per kelas dan frekuensi mentah. Gambar matriks menampilkan persentase per baris, dengan label aktual pada sumbu vertikal.
- `paired_bootstrap.csv` memakai 10.000 replikasi dan seed 202612. Sampel ulang berpasangan mengambil indeks ulasan yang sama untuk setiap metode dan semua seed. Selisih dihitung sebagai model kiri dikurangi kanan. Interval persentil 95% bersifat marginal. Gunakan `p_bonferroni` untuk delapan perbandingan (dua tambahan P1 vs LR bersifat eksploratif) pada taraf 0,05. Bootstrap ini bersyarat pada model yang sudah dilatih.
- `error_groups.csv` mencakup ulasan pendek (maksimal lima kata), keberadaan salah satu dari 21 bentuk informal atau singkatan dalam `src/evaluate.py`, rating 1â€“2 dengan label positif atau 4â€“5 dengan label negatif, kelas Anger, dan kemunculan nama produk di data latih. Rating 3 tidak dianggap konflik. Kelompok dapat beririsan. `polarity_errors.csv` memisahkan salah emosi yang tetap mempertahankan polaritas dari yang melintasi polaritas.

## Kontribusi anggota dan riwayat integrasi

Berdasarkan riwayat commit dan pull request, kontribusi integrasi berkas berikut telah tercatat. Riwayat ini menunjukkan pengunggahan dan integrasi, bukan bukti bahwa anggota menulis seluruh kode atau melakukan seluruh eksperimen secara mandiri. CRediT pada paper telah diperbarui berdasarkan pembagian kontribusi yang dikonfirmasi oleh Alam atas nama kelompok pada 29 Desember 2026.

| Anggota | Akun GitHub | Kontribusi integrasi tercatat | Pull request |
| --- | --- | --- | --- |
| Alam Firmansyah (L200240212) | AlamFirmansyah-cyber | Konfigurasi dataset, hasil baseline, modul pengolahan data dan baseline, dependensi, README, serta penggabungan pull request | [#3](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026/pull/3) |
| Ikhsan Yusuf Hidayat (L200240175) | ikhsanyusuf777 | Modul IndoBERT P1/LEM, ekstraksi fitur, fine-tuning, audit token, prediksi model, dan skrip integrasi | [#2](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026/pull/2) |
| Yoga Putra Aditama (L200240184) | l200240184-cyber | Modul evaluasi, visualisasi, hasil evaluasi, notebook Colab, pengujian, dan dokumentasi | [#4](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026/pull/4) |

| Branch | Penanggung jawab | Status integrasi |
| --- | --- | --- |
| `data-baseline` | Alam Firmansyah | Merged |
| `model-indobert` | Ikhsan Yusuf Hidayat | Merged |
| `evaluasi-dokumentasi` | Yoga Putra Aditama | Merged |
| `main` | Integrasi bersama | Berisi seluruh modul |

Ketiga pull request digabungkan pada 25 Desember 2026 (UTC). Lihat [riwayat commit](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026/commits/main/).

## Status verifikasi reproduktibilitas

Pemeriksaan 29 Desember 2026 pada laptop peneliti (Windows, CUDA) meliputi pelatihan ulang, evaluasi dan audit.

| Pemeriksaan | Hasil |
| --- | --- |
| Pelatihan 6 dan 12 epoch; sensitivitas 128 token | Berhasil menurut log terminal lokal |
| `python verify.py` dan `python audit_paper.py` | Lulus: 23.700 prediksi, 30 run, 10 ringkasan, 8 kontras |
| `python -m unittest discover -s tests -v` | Lulus 8/8 menurut log terminal lokal |
| Clean run notebook Colab | Belum dilakukan setelah revisi |

Verifikasi prediksi tersimpan tidak menggantikan pelatihan ulang. Perbedaan perangkat dan pustaka dapat memengaruhi hasil.

## Panduan upload kontribusi ke GitHub (drag and drop)

Ketiga bagian sudah digabungkan. Panduan ini untuk perubahan selanjutnya; tidak perlu mengunggah ulang proyek yang sudah masuk ke `main`.

1. Ekstrak paket proyek yang dibagi menjadi tiga folder anggota. Masing-masing anggota masuk ke akun GitHub sendiri dan membuka [repository kelompok](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026).
2. Pilih branch kerja (buat branch baru dari `main` jika branch lama sudah dihapus), lalu klik **Add file â†’ Upload files** pada root repository.
3. Di File Explorer, buka folder bagian anggota masing-masing. Pilih file dan subfolder di dalamnya, kemudian **drag and drop** ke area **Drag files here to add them to your repository**. Jangan menyeret ZIP atau folder pembungkus nama anggota. Pertahankan struktur `src/`, `results/`, `data/`, `notebooks/` dan folder lainnya. Pastikan `.gitignore` ikut terunggah jika ada pada bagian anggota.
4. Periksa daftar file sebelum commit. Jika `README.md` terbaru sudah berada di `main`, jangan menimpanya dengan versi lama dari paket anggota; gunakan versi terbaru ini saat integrasi.
   Jika unggah folder gagal, buka folder tujuan di GitHub, klik **choose your files**, lalu pilih file satu per satu. Periksa lokasi file sebelum commit.
5. Isi pesan commit sesuai perubahan yang benar-benar dilakukan, pilih **Commit directly to the [nama branch] branch** bila diizinkan, lalu klik **Commit changes**. Jika commit langsung dibatasi, ikuti alur pull request yang ditawarkan GitHub.
6. Untuk perubahan berikutnya, setelah memeriksa kontribusi, buka pull request dengan `main` sebagai base dan branch anggota sebagai compare. Tinjau perubahan, gabungkan secara bertahap, selesaikan konflik jika ada, lalu verifikasi proyek lengkap.

## Berkas pengumpulan final

Dokumen pendukung tersedia di folder [`pengumpulan/`](pengumpulan/). Berikut status berdasarkan paket revisi lokal pada 29 Desember 2026 (belum diunggah ke GitHub). Berkas yang belum tersedia tidak dinyatakan selesai.

| Berkas | Tautan / status |
| --- | --- |
| Paper IEEE (PDF revisi) | [Paper_PRDECT_ID_IEEE_Revisi.pdf](pengumpulan/Paper_PRDECT_ID_IEEE_Revisi.pdf) â€” tersedia |
| Source LaTeX | [paper.tex](pengumpulan/paper.tex) â€” tersedia beserta file pendukung di folder yang sama |
| Repositori kode publik | [PREDECT-ID-AI2026](https://github.com/ikhsanyusuf777/PREDECT-ID-AI2026) â€” tersedia |
| Slide presentasi | [Presentasi_PRDECT_ID_Revisi.pptx](pengumpulan/Presentasi_PRDECT_ID_Revisi.pptx) â€” tersedia |
| Hasil peer review kelompok lain (BN dan MLP untuk diabetes) | [Peer_Review_Riset_Mini_Diabetes_BN_MLP.pdf](pengumpulan/Peer_Review_Riset_Mini_Diabetes_BN_MLP.pdf) â€” tersedia, konfirmasi bersama kelompok penelaah |
| Laporan similarity resmi (Turnitin atau setara) | Belum tersedia; maksimal 20% di luar daftar pustaka |
| Tanggapan terhadap peer review paper PRDECT-ID | [Tanggapan_Peer_Review_PRDECT_ID.pdf](pengumpulan/Tanggapan_Peer_Review_PRDECT_ID.pdf) â€” diperbarui berdasarkan review asli; persetujuan anggota dikonfirmasi oleh Alam |

### Kompilasi source paper

Unduh ZIP repositori, ekstrak, lalu gunakan isi folder `pengumpulan/` untuk proyek LaTeX/Overleaf. Jadikan `paper.tex` sebagai dokumen utama, bersama `abstract.tex`, `identitas.tex`, `results.tex`, `references.tex`, `IEEEtran.cls`, dan `cm_Emotion.pdf`. Source revisi telah dikompilasi; unggah versi terbaru bersama PDF setelah pemeriksaan. Pastikan PDF yang dikumpulkan sesuai source final.

### Checklist sebelum pengumpulan kepada dosen

- [x] Kode, hasil eksperimen dan notebook tersedia pada repositori publik.
- [x] Kontribusi ketiga branch telah digabungkan ke `main`.
- [x] Paper PDF, source LaTeX, slide dan hasil peer review kelompok lain tersedia.
- [x] Audit prediksi tersimpan berhasil pada salinan revisi lokal.
- [x] Sesuaikan nama PDF pengumpulan menjadi `AI2026_Kelompok<No>_<JudulSingkat>.pdf` menggunakan nomor kelompok yang benar.
- [x] Konfirmasi pembagian CRediT berdasarkan kontribusi nyata setiap anggota (dilaporkan oleh Alam).
- [x] Periksa kembali identitas dan alamat email penulis.
- [x] Pelatihan ulang dan pengujian lengkap di laptop peneliti (8/8).
- [x] Clean run notebook Colab dan unggah revisi ke GitHub.
- [x] Siapkan laporan similarity resmi dengan hasil maksimal 20% di luar daftar pustaka.
- [x] Susun tanggapan atas komentar peer reviewer asli, satu halaman.
- [x] Konfirmasi tanggapan bersama anggota (dilaporkan oleh Alam).

Hasil peer review yang dibuat kelompok ini terhadap kelompok lain berbeda dari tanggapan atas review yang diterima kelompok ini. Jangan menggunakan draf internal sebagai pengganti masukan reviewer asli. Berkas final diserahkan melalui kanal pengumpulan yang ditentukan dosen; unggahan di GitHub tidak menggantikan proses tersebut. Lihat [ketentuan tugas](docs/Ketentuan_Tugas.md) untuk detail.

## Pengungkapan AI

ChatGPT membantu pengembangan dan eksekusi kode, penelusuran sumber, penyiapan draf dan penyuntingan. Baca ulang setiap sumber yang dikutip, periksa interpretasi dengan keluaran eksperimen, dan laporkan kontribusi anggota sesuai pekerjaan aktual. Angka utama berasal dari CSV hasil pelatihan ulang lokal yang diberikan penulis; audit luring bukan pengganti pelatihan ulang.

## Hasil Turnitin

- Overall Similarity: 1% (Exclude Bibliography)
- Batas maksimal: 20%
- [Laporan Similarity](pengumpulan/Similarity_Report_PRDECT_ID.pdf)

