# Pemeriksaan referensi PRDECT-ID — 29 Desember 2026

Pemeriksaan oleh asisten AI terhadap 15 entri di `pengumpulan/references.tex` dalam paket revisi. Tautan di bawah mengarah ke penerbit, repositori data, atau pracetak penulis. Status ini mencatat pemeriksaan metadata dan isi yang tersedia di halaman sumber, bukan pernyataan bahwa semua penulis kelompok telah membaca artikel lengkap.

| Kunci sitasi | Sumber | Hasil pemeriksaan |
| --- | --- | --- |
| sutoyo | [Data in Brief](https://doi.org/10.1016/j.dib.2022.108554) | Cocok: publikasi dataset, 5.400 ulasan, 29 kategori, lima emosi. |
| kaggle | [Kaggle](https://www.kaggle.com/datasets/jocelyndumlao/prdect-id-indonesian-emotion-classification) | Terverifikasi dari keluaran CLI Kaggle yang diberikan Alam: ID 3722886, versi 1, lisensi CC0-1.0, sumber Mendeley. SHA-256 ZIP versi 1 identik dengan ZIP penelitian. Lihat bukti di bawah. |
| original | [Mendeley Data](https://data.mendeley.com/datasets/574v66hf2v/1) | Cocok: versi 1, 19 Mei 2022, DOI, lisensi CC BY 4.0, Sutoyo sebagai kontributor pertama. |
| bert | [ACL Anthology](https://aclanthology.org/N19-1423/) | Cocok: BERT, Devlin dkk., NAACL 2019. |
| nlu | [ACL Anthology](https://aclanthology.org/2020.aacl-main.85/) | Cocok: IndoNLU, Wilie dkk., AACL-IJCNLP 2020. |
| lem | [ACL Anthology](https://aclanthology.org/2020.coling-main.66/) | Cocok: IndoLEM dan IndoBERT, COLING 2020. |
| pang | [ACL Anthology](https://aclanthology.org/W02-1011/) | Cocok: EMNLP 2002, hlm. 79–86, DOI 10.3115/1118693.1118704. |
| wang | [ACL Anthology](https://aclanthology.org/P12-2018/) | Cocok: Baselines and Bigrams, ACL 2012, hlm. 90–94. |
| hadi | [IEEE Xplore](https://ieeexplore.ieee.org/document/10348996) | Judul dan abstrak cocok; membandingkan TF-IDF, Word2Vec, LR/SVC dan IndoBERT. Halaman penuh belum diperiksa. |
| ari | [Pixel](https://journal.stekom.ac.id/index.php/pixel/article/view/2010) | Cocok: penulis, DOI, penggunaan PRDECT-ID dan embedding kontekstual, DT/NB/KNN. |
| putro | [Jutisi](https://ojs.stmik-banjarbaru.ac.id/index.php/jutisi/article/view/3872) | Cocok: judul, DOI, hlm. 1625–1638, 5.261 ulasan, pembagian 70/15/15 dan pembanding LR. PDF lengkap diperiksa dari unggahan anggota; lihat catatan akhir. |
| chris | [arXiv](https://arxiv.org/abs/2509.14611) | Teks pracetak bagian kesimpulan dan [versi penerbit](https://doi.org/10.1016/j.procs.2025.08.284) mengonfirmasi akurasi 80% setelah penalaan dan augmentasi. Versi terbit: Procedia Computer Science, vol. 269, hlm. 321–330, 2025. Entri pracetak telah diganti dengan versi terbit pada revisi ini. Akurasi bukan pembanding langsung macro-F1. |
| lingga | [JTIM](https://journal.sekawan-org.id/index.php/jtim/en/article/view/1240) | Cocok: integrasi teks/metadata, 5.204 ulasan dan validasi berdasarkan kelompok produk (5 × 3). PDF lengkap diperiksa dari unggahan anggota; lihat catatan akhir. |
| lora | [OpenReview](https://openreview.net/forum?id=nZeVKeeFYf9), [Microsoft Research](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/), [arXiv](https://arxiv.org/abs/2106.09685) | Judul, penulis dan prinsip pembekuan bobot terkonfirmasi; publikasi ICLR 2022 terindeks. Halaman forum OpenReview memerlukan verifikasi browser. Implementasi penelitian ini adalah adaptasi parsial FFN, bukan replikasi penuh LoRA asli. |
| dror | [ACL Anthology](https://aclanthology.org/P18-1128/) | Cocok: pedoman uji signifikansi NLP, ACL 2018. |

## Tindak lanjut anggota

- Verifikasi versi/lisensi Kaggle selesai berdasarkan keluaran CLI dan hash yang diberikan anggota.
- Baca teks lengkap sumber yang digunakan untuk klaim metode dan hasil, terutama yang baru diperiksa pada tingkat abstrak/metadata. Jangan menyatakan pembacaan lengkap sebelum benar-benar dilakukan.
- Pertahankan atribusi dataset asli dan bedakan pracetak dari artikel jurnal/prosiding.
- Pembagian CRediT dan tanggapan peer review dikonfirmasi disetujui oleh anggota (laporan Alam, 29 Desember 2026).

## Bukti verifikasi dataset — 29 Desember 2026

- URL versi: https://www.kaggle.com/datasets/jocelyndumlao/prdect-id-indonesian-emotion-classification/versions/1
- Metadata API: `datasetId=3722886`, `ownerUser=jocelyndumlao`, `licenses=[{"name":"CC0-1.0"}]`.
- SHA-256 arsip penelitian `data/prdect.zip` dan arsip v1 hasil unduhan terpisah: `593CA6ADBB02532FE5560D8BD751DCC80549F62C504C2953352A065487B5FEEB`. Keduanya identik berdasarkan log PowerShell anggota.
- Hash arsip ZIP berbeda objek dari hash CSV dalam `src/data.py`; jangan mengganti konstanta hash CSV.
- Atribusi sumber Mendeley CC BY 4.0 tetap dipertahankan.

## Pemeriksaan lanjutan klaim naskah

| Rujukan | Bagian diperiksa | Kesimpulan |
|---|---|---|
| Sutoyo | [Artikel penerbit](https://doi.org/10.1016/j.dib.2022.108554), abstrak dan Specifications Table | 5.400 ulasan Tokopedia, 29 kategori, lima emosi dan label sentimen; sesuai. |
| Devlin | [PDF](https://aclanthology.org/N19-1423.pdf), abstrak dan pendahuluan | Representasi dua arah; sesuai. |
| Wilie | [PDF](https://aclanthology.org/2020.aacl-main.85.pdf), bagian 3.2 | Korpus Indo4B formal dan informal; sesuai. |
| Koto | [PDF](https://aclanthology.org/2020.coling-main.66.pdf), pendahuluan | IndoLEM tujuh tugas dan model IndoBERT monolingual; sesuai. |
| Pang | [PDF](https://aclanthology.org/W02-1011.pdf), abstrak | NB, maximum entropy dan SVM pada ulasan film; sesuai. |
| Wang | [PDF](https://aclanthology.org/P12-2018.pdf), abstrak dan bagian 4.4 | Manfaat bigram bergantung tugas; sesuai. |
| Hu | [Teks lengkap arXiv](https://arxiv.org/html/2106.09685), bagian 4.1 | Matriks bobot asli dibekukan dan pembaruan berpangkat rendah dilatih; sesuai prinsip adaptasi parsial proyek, bukan klaim implementasi identik. |
| Dror | [PDF](https://aclanthology.org/P18-1128.pdf), bagian 3.2–3.3 | Paired bootstrap menggunakan pengambilan ulang dengan pengembalian; sesuai dasar pemilihan metode. |
| Christian | [Penerbit](https://doi.org/10.1016/j.procs.2025.08.284) dan [kesimpulan pracetak](https://arxiv.org/html/2509.14611v1) | Akurasi 80%, augmentasi; versi terbit sudah digunakan pada revisi final. |
| Hadiwijaya | [IEEE](https://ieeexplore.ieee.org/abstract/document/10348996), abstrak dan [salinan terindeks](https://www.researchgate.net/publication/376547929_Sentiment_Analysis_on_Tokopedia_Product_Reviews_using_Natural_Language_Processing) | Sentimen dan metrik evaluasi sesuai; PDF lengkap masih perlu ditinjau anggota. |
| Ariyanto | [Abstrak penerbit](https://journal.stekom.ac.id/index.php/pixel/article/view/2010) | DT, NB, KNN dan embedding kontekstual sesuai; PDF belum diperiksa lengkap. |
| Putro | [Abstrak penerbit terindeks](https://ojs.stmik-banjarbaru.ac.id/index.php/jutisi/article/view/3872) | LR dengan TF-IDF/Sentence-IndoBERT; 5.261 ulasan dan rasio 70/15/15 didukung abstrak terindeks. PDF lengkap kemudian diperiksa dari unggahan anggota. |
| Nusantara | [Abstrak penerbit](https://journal.sekawan-org.id/index.php/jtim/en/article/view/1240) | Pengelompokan produk dan integrasi metadata sesuai; PDF lengkap kemudian diperiksa dari unggahan anggota. |

Status: metadata dan klaim utama diperiksa oleh asisten AI pada bagian yang tersedia. Tidak menyatakan seluruh halaman artikel telah dibaca atau seluruh anggota telah mengonfirmasi.

## Pemeriksaan lanjutan, 29 Desember 2026

- Ariyanto dkk.: [PDF penerbit](https://journal.stekom.ac.id/index.php/pixel/article/download/2010/1489), bagian 2–4, Tabel 1–2: menggunakan embedding kontekstual; KNN memperoleh F1 0,61, NB 0,56, pohon keputusan 0,53. Data diseimbangkan menjadi 600 per emosi sehingga protokolnya berbeda dari penelitian ini. Kekeliruan Happy/Love dan Sadness/Fear dibahas. Teks metode, hasil dan kesimpulan diperiksa; tangkapan halaman PDF dari layanan pencarian tidak tersedia.
- Hadiwijaya dkk.: [salinan Article in Press](https://www.researchgate.net/publication/376547929_Sentiment_Analysis_on_Tokopedia_Product_Reviews_using_Natural_Language_Processing), bagian III–V: TF-IDF, Word2Vec, LR/SVC, IndoBERT; split 80/20 disebutkan. Salinan menulis akurasi IndoBERT 91% pada pembahasan dan 92% pada kesimpulan; jangan menggunakan angka tunggal ini tanpa klarifikasi. Klaim kualitatif dalam paper kita tetap sesuai. Versi final IEEE belum diperiksa lengkap.
- Christian dkk.: [versi penerbit](https://doi.org/10.1016/j.procs.2025.08.284), abstrak, metadata dan teks yang tersedia; akurasi 80% setelah penalaan dengan augmentasi. Sitasi diperbarui menjadi Procedia Computer Science 269 (2025), 321–330.
- Putro dan Ardiansyah: [halaman jurnal](https://ojs.stmik-banjarbaru.ac.id/index.php/jutisi/article/view/3872); PDF kemudian diterima dari anggota dan diperiksa; lihat catatan akhir.
- Nusantara dan Dewi: [halaman jurnal](https://journal.sekawan-org.id/index.php/jtim/en/article/view/1240); abstrak mendukung validasi berbasis kelompok produk, namun [PDF](https://journal.sekawan-org.id/index.php/jtim/en/article/view/1240/606) kemudian diterima dari anggota dan diperiksa; lihat catatan akhir.

Status: pemeriksaan klaim utama diperluas; tidak menyatakan bahwa seluruh 13 artikel ilmiah telah dibaca lengkap. Konfirmasi kontribusi dan tanggapan peer review oleh anggota dilaporkan Alam.


## Penyelesaian pemeriksaan dua PDF — 29 Desember 2026

Kedua PDF diunggah oleh Alam dan diperiksa oleh asisten AI, termasuk metode, tabel hasil, pembahasan, keterbatasan, kesimpulan, serta identitas bibliografis. Klaim pada `pengumpulan/paper.tex` dan entri `pengumpulan/references.tex` dalam paket `PRDECT-ID-Revisi-Siap-Colab.zip` sesuai dengan kedua artikel; tidak diperlukan perubahan angka eksperimen atau sitasi.

### Putro dan Ardiansyah (2026) — selesai

- Sumber: `JUTISI+15(4)+11+1625+-1638_+Miko.pdf`, 14 halaman, Jutisi 15(4), 1625–1638, DOI [10.35889/jutisi.v15i4.3872](https://doi.org/10.35889/jutisi.v15i4.3872).
- Bagian 2.2–2.5, Tabel 3 dan 4 (hlm. 1627–1630, 1633): 5.400 ulasan awal, 57 baris berkonflik dan 82 duplikat dikeluarkan, 5.261 ulasan tersisa; 3.682 latih, 789 validasi, 790 uji. Jumlah data uji Anger 99 dan Sadness 176 berbeda dari penelitian kelompok (100 dan 175). Kesamaan jumlah total tidak menjamin kesamaan anggota set uji.
- Bagian 2.6–2.8 (hlm. 1630–1632): TF-IDF unigram–bigram dibandingkan dengan Sentence-IndoBERT frozen menggunakan Logistic Regression yang sama.
- Tabel 7 (hlm. 1634): macro-F1 TF-IDF 60,88% (akurasi 64,05%) dan Sentence-IndoBERT 59,28% (akurasi 63,67%).
- Bagian 3.2 dan 4 (hlm. 1636–1637): keterbatasan satu pembagian data, satu pengklasifikasi dan tanpa fine-tuning; usulan beberapa seed serta adaptasi model. Klaim relevan pada paper kelompok terkonfirmasi. Tidak menyimpulkan keunggulan lintas penelitian secara langsung.

### Nusantara dan Dewi (2026) — selesai

- Sumber: `1086_1097__1240_JTIM.pdf`, 12 halaman, JTIM 8(4), 1086–1097, DOI [10.35746/jtim.v8i4.1240](https://doi.org/10.35746/jtim.v8i4.1240).
- Bagian 2.1 dan Tabel 1 (hlm. 1088): 5.400 ulasan menjadi 5.204 setelah normalisasi, konflik label dan deduplikasi. Pembersihan berbeda dari penelitian kelompok.
- Bagian 2.3–2.5 (hlm. 1089–1090): SVM, Random Forest, IndoBERT P1 end-to-end, 128 token, maksimal 4 epoch, class weighting; StratifiedGroupKFold 5 × 3, 1.283 grup, uji-t corrected repeated k-fold dan koreksi Holm.
- Tabel 3 (hlm. 1091): IndoBERT teks 0,659 ± 0,022; teks dan metadata plus Customer Rating 0,661 ± 0,015. Bukan pembanding langsung untuk partial LoRA dan holdout penelitian kelompok.
- Tabel 5 dan bagian 4.2 (hlm. 1092, 1094): manfaat metadata pada SVM signifikan pada validasi acak per baris (p=0,0035), tetapi tidak pada validasi berbasis grup (p Holm=0,053). Mendukung pembahasan risiko kebocoran tingkat produk; analisis `product_seen` kelompok bukan pengganti evaluasi product-grouped split.
- Bagian 4.5 dan 5 (hlm. 1095): keterbatasan satu platform, hiperparameter tetap, batas epoch dan satu arsitektur fusion. Klaim relevan pada paper kelompok terkonfirmasi.

### Status akhir pemeriksaan rujukan

- Dua PDF yang sebelumnya tidak dapat diakses: selesai diperiksa.
- Metadata 15 entri dan klaim utama yang digunakan dalam naskah: telah diperiksa sebagaimana rincian di atas.
- Tidak mengklaim seluruh artikel lain telah dibaca halaman demi halaman. Versi final IEEE Hadiwijaya masih belum diperiksa penuh; pemeriksaan sebelumnya mencakup abstrak dan salinan Article in Press. Catatan ini adalah bukti pemeriksaan asisten AI, bukan pernyataan pembacaan pribadi seluruh anggota.
