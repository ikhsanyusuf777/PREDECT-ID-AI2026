# Sumber dan versi

Data utama adalah [PRDECT-ID: Indonesian Emotion Classification, Jocelyn Dumlao, versi 1, 11 September 2023](https://www.kaggle.com/datasets/jocelyndumlao/prdect-id-indonesian-emotion-classification). Halaman tersebut merujuk pada [arsip Mendeley Data milik R. Sutoyo dkk.](https://doi.org/10.17632/574v66hf2v.1). Artikel pendamping di [Data in Brief](https://doi.org/10.1016/j.dib.2022.108554) mendeskripsikan proses koleksi dan anotasi.

Metadata Kaggle yang diperiksa pada 22 Desember 2026 mencantumkan CC0. Arsip asli Mendeley Data v1 menyatakan [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Atribusi kepada pengumpul dan pengunggah dipertahankan. Distribusi proyek ini tidak memuat teks mentah, bobot model, atau kredensial akun.

Program memeriksa SHA-256 isi CSV asli sebelum memprosesnya. Jangan simpan ulang CSV melalui Excel karena byte dapat berubah. Simpan unduhan manual sebagai `data/prdect.zip` tanpa mengekstrak atau letakkan `data/PRDECT-ID Dataset.csv` di folder ini. Kode memprioritaskan CSV jika keduanya tersedia.

- Sumber versi dan lisensi diperiksa melalui [API Kaggle](https://api.kaggle.com/v1/datasets/view/jocelyndumlao/prdect-id-indonesian-emotion-classification).
- Berkas CSV sebesar 1.262.177 byte berisi 5.400 rekaman dan 11 kolom.
- Sidik CSV adalah `1dfdde6bb169ad57aab4211ecf45a75a4111b774ab43932f6d39c349bfd92bde`.
- Nomor `row_id` berbasis nol mengikuti posisi rekaman CSV setelah pembacaan dengan pandas. Nomor ini tidak sama dengan nomor baris fisik saat teks memuat baris baru.
- Perubahan mencakup NFKC, casefold, spasi tunggal, pengeluaran seluruh kelompok berlabel tidak konsisten, dan pengambilan kemunculan pertama per teks konsisten. Teks tidak diterjemahkan atau diaugmentasi.
- Jangan memublikasikan kutipan yang dapat memuat nomor telepon, alamat, nama pengguna, atau informasi identitas. Kode audit hanya menulis ID dan label untuk penelusuran kesalahan.
