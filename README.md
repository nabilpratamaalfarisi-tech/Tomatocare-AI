# 🍅 TomatoCare AI
### Sistem Deteksi Penyakit Daun Tomat Menggunakan Deep Learning (VGG16)

## 1. Deskripsi Project

**TomatoCare AI** adalah aplikasi berbasis web yang dibuat untuk membantu mengenali kemungkinan penyakit pada daun tanaman tomat menggunakan teknologi Artificial Intelligence (AI) dan Deep Learning.

Pengguna cukup mengunggah foto daun tomat dalam format JPG, JPEG, atau PNG. Sistem kemudian menganalisis gambar menggunakan model Convolutional Neural Network (CNN) dengan arsitektur VGG16 dan menampilkan hasil klasifikasi, tingkat keyakinan prediksi, serta saran penanganan awal.

Project ini dikembangkan menggunakan Google Colab untuk proses pengolahan dataset dan pelatihan model, kemudian diimplementasikan menjadi aplikasi web menggunakan Python dan Streamlit.

## 2. Tujuan Project

- Membuat sistem yang dapat mengenali kemungkinan penyakit pada daun tomat melalui gambar.
- Menerapkan metode Deep Learning menggunakan arsitektur VGG16.
- Mengembangkan model klasifikasi gambar menjadi aplikasi web yang mudah digunakan.
- Memberikan informasi awal mengenai kondisi daun dan saran penanganannya.

## 3. Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| Google Colab | Pengolahan dataset dan training model |
| TensorFlow & Keras | Pembuatan dan pelatihan model Deep Learning |
| VGG16 | Arsitektur CNN untuk klasifikasi gambar |
| NumPy | Pengolahan data gambar |
| Matplotlib | Visualisasi hasil evaluasi |
| Streamlit | Pembuatan aplikasi web |
| Pillow (PIL) | Membaca dan mengolah gambar |
| Hugging Face | Penyimpanan dan pengambilan model AI |
| GitHub | Penyimpanan kode program |

## 4. Proses Pembuatan Model di Google Colab

Pengembangan model dilakukan melalui beberapa tahapan berikut.

### A. Persiapan Dataset

Dataset gambar daun tomat disiapkan dan diakses melalui Google Drive yang dihubungkan dengan Google Colab.

Dataset memiliki tiga bagian utama:
- **Train:** Data untuk melatih model.
- **Validation:** Data untuk memantau proses pelatihan dan performa model.
- **Test:** Data untuk menguji kemampuan model setelah pelatihan.

Setelah pemeriksaan dan penghapusan gambar duplikat, data yang digunakan dalam proses pemodelan berjumlah:

| Pembagian Data | Jumlah Gambar |
|---|---:|
| Training | 701 |
| Validation | 200 |
| Testing | 100 |
| **Total** | **1.001** |

### B. Pengolahan Data (Preprocessing)

Sebelum digunakan untuk training, gambar melalui proses pengolahan data, yaitu:
1. Membaca gambar berdasarkan informasi label dari file XML.
2. Mengubah ukuran gambar menjadi 160 × 160 piksel.
3. Mengubah gambar menjadi array numerik.
4. Melakukan preprocessing menggunakan fungsi `preprocess_input` dari VGG16.
5. Mengubah nama kelas penyakit menjadi label numerik agar dapat diproses oleh model.

### C. Menentukan Kelas Klasifikasi

Model dirancang untuk mengenali 10 kategori kondisi daun tomat:

1. Bacterial Spot
2. Early Blight
3. Healthy
4. Late Blight
5. Leaf Mold
6. Mosaic Virus
7. Septoria Spot
8. Spotted Spider Mites
9. Target Spot
10. Yellow Leaf Curl

### D. Pembuatan Model VGG16

Model menggunakan arsitektur **VGG16** dengan bobot awal dari ImageNet (`weights='imagenet'`).

Pada tahap awal, lapisan utama VGG16 dibekukan (*frozen*) agar bobot yang sudah dipelajari sebelumnya tetap digunakan.

Kemudian ditambahkan beberapa lapisan klasifikasi:
- Global Average Pooling
- Dense dengan 256 neuron dan aktivasi ReLU
- Dropout sebesar 0.5
- Dense output dengan 10 neuron dan aktivasi Softmax

Model dikompilasi menggunakan optimizer Adam dengan learning rate 0.0001.

### E. Training Model

Proses training dilakukan menggunakan data training dan validation dengan pengaturan:
- Epoch maksimal: 10
- Batch size: 32
- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Metric: Accuracy

Training juga menggunakan `EarlyStopping` untuk menghentikan pelatihan ketika performa validation tidak mengalami perbaikan selama beberapa epoch, serta `ModelCheckpoint` untuk menyimpan model terbaik.

### F. Fine-Tuning Model

Setelah training awal, dilakukan proses fine-tuning untuk meningkatkan kemampuan model dalam mengenali karakteristik gambar daun tomat.

Pada tahap ini, hanya lapisan **block5** pada VGG16 yang dibuka untuk dilatih kembali. Lapisan lainnya tetap dibekukan.

Learning rate diturunkan menjadi 0.00001 agar proses penyesuaian bobot berjalan lebih kecil dan terkontrol.

### G. Evaluasi Model

Evaluasi dilakukan menggunakan data testing yang tidak digunakan dalam proses training.

Pengujian menggunakan:
- Accuracy
- Loss
- Confusion Matrix
- Classification Report

Hasil pengujian pada notebook:

| Tahapan Model | Test Accuracy |
|---|---:|
| Training awal VGG16 | 51% |
| Setelah Fine-Tuning | 73% |

Berdasarkan hasil tersebut, fine-tuning meningkatkan akurasi pengujian dari 51% menjadi 73%.

### H. Penyimpanan Model

Setelah proses training dan evaluasi selesai, model disimpan dalam format `.keras` dengan nama:

`tomato_vgg16_final.keras`

Daftar nama kelas juga disimpan dalam file:

`class_names.json`

Kedua file tersebut kemudian disimpan ke Google Drive dan diunggah ke Hugging Face agar dapat digunakan oleh aplikasi web tanpa harus melatih ulang model.

Repository model: `Nabilzk001/tomatocare-vgg16`

## 5. Proses Pembuatan Aplikasi Web

Setelah model selesai dibuat, tahap berikutnya adalah mengembangkan aplikasi web menggunakan Streamlit.

Aplikasi dibuat menggunakan file `app.py` dan menghubungkan model yang tersimpan di Hugging Face.

### Alur Kerja Aplikasi

1. Pengguna membuka halaman TomatoCare.
2. Pengguna mengunggah foto daun tomat.
3. Sistem membaca dan mengubah ukuran gambar menjadi 160 × 160 piksel.
4. Gambar diproses menggunakan preprocessing VGG16.
5. Model melakukan prediksi terhadap gambar.
6. Sistem mengambil hasil klasifikasi dengan nilai prediksi tertinggi.
7. Aplikasi menampilkan nama kondisi daun, persentase keyakinan, kemungkinan kelas lainnya, dan saran penanganan awal.
8. Hasil pemeriksaan dimasukkan ke bagian riwayat analisis.

### Fitur Aplikasi

- **Upload Gambar:** Mengunggah foto daun tomat dengan format JPG, JPEG, atau PNG.
- **Analisis Penyakit:** Mengidentifikasi kemungkinan kondisi daun menggunakan model VGG16.
- **Hasil Prediksi:** Menampilkan hasil klasifikasi dan tingkat keyakinan model.
- **Kemungkinan Lain:** Menampilkan hingga tiga kemungkinan hasil prediksi teratas.
- **Saran Penanganan:** Memberikan informasi dan langkah awal berdasarkan kondisi yang terdeteksi.
- **Peringatan Keyakinan Rendah:** Memberikan peringatan jika nilai keyakinan prediksi di bawah 60%.
- **Riwayat Analisis:** Menampilkan maksimal 12 hasil pemeriksaan terakhir selama sesi pengguna berlangsung.
- **Hapus Riwayat:** Menghapus daftar riwayat analisis yang tersimpan pada sesi tersebut.

## 6. Proses Deployment Aplikasi

Aplikasi TomatoCare dipublikasikan menggunakan **Streamlit Community Cloud** dengan source code yang disimpan di GitHub.

Tahapan deployment:

1. Membuat repository project di GitHub.
2. Mengunggah file aplikasi `app.py`.
3. Menambahkan file `requirements.txt` yang berisi daftar library yang dibutuhkan.
4. Menghubungkan repository GitHub dengan Streamlit Community Cloud.
5. Mengatur file utama aplikasi menjadi `app.py`.
6. Melakukan deployment hingga aplikasi dapat diakses melalui browser.
7. Model diambil secara otomatis dari Hugging Face ketika aplikasi membutuhkan model untuk melakukan prediksi.

Dengan proses tersebut, pengguna dapat menggunakan TomatoCare secara online tanpa perlu menjalankan program Python secara manual di komputer.

## 7. Struktur File Project

```text
TomatoCare-AI/
│
├── app.py
│   └── Program utama aplikasi web Streamlit
│
├── requirements.txt
│   └── Daftar library dan dependensi aplikasi
│
├── README.md
│   └── Dokumentasi project
│
└── TomatoCare_AI.ipynb
    └── Notebook pengolahan dataset,
        training, fine-tuning, dan evaluasi model
```

File model `tomato_vgg16_final.keras` dan `class_names.json` disimpan di repository Hugging Face, bukan di dalam repository aplikasi GitHub.

## 8. Library yang Digunakan

Daftar dependensi aplikasi pada `requirements.txt`:

```text
streamlit>=1.40
tensorflow
huggingface_hub
pillow
numpy
```

## 9. Catatan dan Batasan Sistem

- Hasil prediksi merupakan kemungkinan kondisi penyakit berdasarkan model, bukan diagnosis pasti.
- Akurasi model berdasarkan pengujian pada notebook adalah 73% setelah fine-tuning.
- Kualitas foto, pencahayaan, jarak kamera, dan kondisi daun dapat memengaruhi hasil prediksi.
- Riwayat analisis saat ini menggunakan `st.session_state`, sehingga tidak disimpan secara permanen setelah sesi berakhir.
- Saran penanganan yang ditampilkan merupakan informasi awal dan tetap perlu disesuaikan dengan kondisi tanaman sebenarnya.

## 10. Kesimpulan

TomatoCare AI merupakan penerapan teknologi Deep Learning untuk membantu mengenali kemungkinan penyakit pada daun tanaman tomat melalui gambar.

Proses pengembangan dimulai dari persiapan dataset, preprocessing gambar, pembuatan model VGG16, training, fine-tuning, hingga evaluasi menggunakan data testing. Model yang telah selesai dilatih kemudian disimpan di Hugging Face dan diintegrasikan ke aplikasi web menggunakan Streamlit.

Dengan adanya aplikasi ini, proses pemeriksaan awal kondisi daun tomat dapat dilakukan dengan lebih mudah melalui browser. TomatoCare diharapkan dapat menjadi alat bantu informasi awal bagi pengguna dalam mengenali kondisi tanaman tomat.

---

**TomatoCare AI**  
*AI-Based Tomato Leaf Disease Detection*  
Developed using Python, TensorFlow, VGG16, Streamlit, and Hugging Face.
