# Klasifikasi Emosi dan Sentimen Ulasan Produk Tokopedia: Perbandingan IndoBERT dan Naive Bayes + TF-IDF pada Dataset PRDECT-ID

Riset mini TIF1347 Kecerdasan Buatan, rumpun E, Deep Learning for NLP. Repositori ini disiapkan untuk kode Python, notebook mandiri, indeks pembagian data, prediksi setiap pengulangan, dan dokumentasi reproduksi. Paper IEEE dan slide berada di paket pengumpulan terpisah.

## Ringkasan hasil uji

Macro-F1 pada 790 ulasan uji yang sama, dalam rerata ± simpangan baku tiga pengulangan.

| Model | Emosi | Sentimen |
| --- | ---: | ---: |
| Naive Bayes + TF-IDF | 0,5212 ± 0,0132 | 0,9555 ± 0,0034 |
| Regresi logistik + TF-IDF | 0,5465 ± 0,0052 | 0,9568 ± 0,0022 |
| IndoBERT P1 | **0,5966 ± 0,0324** | **0,9721 ± 0,0025** |
| IndoBERT LEM | 0,5082 ± 0,0045 | 0,9056 ± 0,0037 |
| Ablasi NB unigram | 0,4770 ± 0,0067 | 0,9373 ± 0,0026 |

Selisih P1 terhadap Naive Bayes mencapai 7,54 poin persentase pada emosi dan 1,66 poin pada sentimen. Dengan koreksi Bonferroni untuk enam perbandingan, selisih emosi signifikan (p = 0,0018). Selisih sentimen belum signifikan (p = 0,0942). Selisih dihitung sebelum pembulatan. Sebanyak 778 dari 845 kesalahan emosi P1 masih mempertahankan polaritas. Jalankan `python audit_paper.py` untuk menelusuri angka dalam tabel dan analisis kesalahan dari CSV.

## Mulai dari sini

1. Clone repositori. Buka direktori repositori di VS Code. Terminal harus berada satu tingkat dengan `run.py`.
2. Untuk melihat hasil yang sudah dihitung, buka `results/summary.csv` dan `results/paired_bootstrap.csv`. Jalankan `python verify.py` untuk menghitung ulang metrik langsung dari prediksi secara luring. Langkah ini hanya membutuhkan Python, tanpa instalasi paket atau pelatihan ulang.
3. Untuk melatih ulang di Google Colab, unggah `notebooks/PRDECT_ID_Colab.ipynb` ke [Colab](https://colab.research.google.com/) dan pilih **Run all** dalam sesi baru. Sel kode menuliskan modul, mengambil data Kaggle, memeriksa versi, melatih model dan mengemas keluaran. Internet diperlukan. GPU bisa dipilih melalui menu Runtime. Gunakan notebook ini juga untuk Kaggle dengan internet aktif.
4. Untuk menjalankan ulang di komputer sendiri, ikuti perintah di bawah. Simpan salinan hasil lama jika ingin membandingkannya. Proses menulis ulang folder `results`.
5. Periksa checklist dosen dan dokumen pengumpulan terpisah. Tautan publik, laporan similarity resmi, dan komentar asli penelaah perlu dilengkapi oleh kelompok.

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

Perintah `run.py all` menggunakan enam thread saat mengekstrak fitur di CPU secara bawaan. Pada eksperimen dalam paper, tahap ini memakai enam thread untuk P1 dan satu untuk LEM. Jika ingin menyamakan pengaturan pada Windows, gunakan rangkaian berikut sebagai pengganti `run.py all` setelah instalasi. Seluruh tahap pelatihan berikutnya tetap menggunakan satu thread di CPU.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python run.py classical
$env:PRDECT_THREADS = "6"
& $python -m src.features P1
$env:PRDECT_THREADS = "1"
& $python -m src.features LEM
& $python run.py token_audit
& $python run.py finetune
& $python run.py evaluate
& $python verify.py
Remove-Item Env:PRDECT_THREADS
```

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
- `paired_bootstrap.csv` memakai 10.000 replikasi dan seed 202612. Sampel ulang berpasangan mengambil indeks ulasan yang sama untuk setiap metode dan semua seed. Selisih dihitung sebagai model kiri dikurangi kanan. Interval persentil 95% bersifat marginal. Gunakan `p_bonferroni` untuk enam perbandingan utama pada taraf 0,05. Bootstrap ini bersyarat pada model yang sudah dilatih.
- `error_groups.csv` mencakup ulasan pendek (maksimal lima kata), keberadaan salah satu dari 21 bentuk informal atau singkatan dalam `src/evaluate.py`, rating 1–2 dengan label positif atau 4–5 dengan label negatif, kelas Anger, dan kemunculan nama produk di data latih. Rating 3 tidak dianggap konflik. Kelompok dapat beririsan. `polarity_errors.csv` memisahkan salah emosi yang tetap mempertahankan polaritas dari yang melintasi polaritas.

## Kontribusi anggota (rencana kerja)

Pembagian berikut merupakan penugasan, bukan klaim bahwa anggota telah menyelesaikannya. Setiap anggota memeriksa, menguji, dan mencatat perubahan yang benar-benar dilakukan dengan akun GitHub masing-masing. Sesuaikan CRediT di paper dengan kontribusi aktual.

| Anggota | Fokus | Modul |
| --- | --- | --- |
| Alam Firmansyah (L200240212) | Data, preprocessing, EDA, baseline NB/LR | `src/data.py`, `src/baseline.py`, `data/` |
| Ikhsan Yusuf Hidayat (L200240175) | IndoBERT P1/LEM, tokenisasi, fine-tuning dan integrasi | `src/features.py`, `src/finetune.py`, `src/token_audit.py`, `run.py` |
| Yoga Putra Aditama (L200240184) | Evaluasi, visualisasi, verifikasi, pengujian dan dokumentasi | `src/evaluate.py`, `src/plots.py`, `verify.py`, `audit_paper.py`, `tests/`, `notebooks/` |

## Naskah dan pengumpulan

Paper IEEE, source LaTeX/Word, slide, dan dokumen peer review berada di paket pengumpulan terpisah. Isi nama, nomor kelompok, afiliasi, email, URL GitHub publik dan CRediT aktual. Pastikan PDF dan source konsisten, periksa similarity (maksimal 20% di luar daftar pustaka) dan tanggapi masukan peer review asli.

## Pengungkapan AI

ChatGPT membantu pengembangan dan eksekusi kode, penelusuran sumber, penyiapan draf dan penyuntingan. Baca ulang setiap sumber yang dikutip, periksa interpretasi dengan keluaran eksperimen, dan laporkan kontribusi anggota sesuai pekerjaan aktual. Angka yang tersimpan berasal dari paket penelitian yang diberikan; audit luring bukan pengganti pelatihan ulang.
