# ORII — Online Retail II Dashboard (Final 4-Page Package)

## Struktur navigasi
1. Data & Performance Explorer
2. Apriori Association Recommender
3. K-Means Clustering & Profile Analysis
4. Methodology & Algorithm Performance

## Segmentasi K-Means (K=4)
- Cluster 0: **Pelanggan Berisiko**
- Cluster 1: **Pembeli Satu Kali**
- Cluster 2: **Pelanggan Setia**
- Cluster 3: **Pelanggan Potensial**

Nama tersebut merupakan interpretasi bisnis dari profil median RFM. ID cluster tetap merupakan label teknis, bukan peringkat. K=4 dipertahankan sebagai pilihan segmentasi bisnis provisional; evaluasi internal pada notebook menunjukkan K=2 memperoleh metrik internal yang lebih baik. Dashboard menampilkan catatan metodologis ini.

## Palet warna
- Midnight Navy `#172B4D` — sidebar dan identitas utama
- Deep Blue `#24476B` — judul, heading, elemen utama
- Steel Blue `#527A9B` — grafik dan elemen sekunder
- Vibrant Orange `#F28C28` — KPI utama dan highlight
- Soft Orange `#F7B267` — aksen tambahan
- Light Blue `#EAF1F8` — area pendukung
- Off White `#F7F9FC` — latar utama
- Pure White `#FFFFFF` — card dan panel
- Slate Gray `#64748B` — teks sekunder
- Soft Border `#E2E8F0` — border

## Isi paket
- `online_retail_streamlit_deployment/app.py`
- `online_retail_streamlit_deployment/requirements.txt`
- `online_retail_streamlit_deployment/.streamlit/config.toml`
- CSV/CSV.GZ hasil notebook dan audit metodologi
- `requirements.txt` dan `.streamlit/config.toml` di root repository untuk memudahkan deteksi Streamlit Community Cloud

## Menjalankan secara lokal
```bash
pip install -r requirements.txt
streamlit run online_retail_streamlit_deployment/app.py
```

## Deployment ke GitHub dan Streamlit Community Cloud
1. Ekstrak ZIP.
2. Salin folder `online_retail_streamlit_deployment` ke root repository GitHub. Ganti folder aplikasi lama dengan folder baru ini, jangan membuat folder bertingkat dengan nama yang sama.
3. Salin file `requirements.txt` dan folder `.streamlit` dari root ZIP ke root repository GitHub (di luar folder aplikasi).
4. Pastikan seluruh CSV/CSV.GZ tetap berada satu folder dengan `app.py` di `online_retail_streamlit_deployment/`.
5. Atur **Main file path** menjadi `online_retail_streamlit_deployment/app.py`.
6. Commit dan push. Streamlit Community Cloud akan membangun ulang aplikasi.

## Catatan tentang data
- File ekspor saat ini tidak memiliki taksonomi kategori produk yang terstruktur. Karena itu, halaman 1 menyediakan filter wilayah/negara dan pencarian item; kontrol kategori ditampilkan nonaktif dengan penjelasan. Jika kolom kategori tersedia pada ekspor berikutnya, filter tersebut dapat diaktifkan.
- Simulasi keranjang Apriori hanya menampilkan rekomendasi berdasarkan aturan asosiasi, bukan transaksi atau checkout nyata.
- PCA digunakan untuk visualisasi 2D; K-Means tetap menggunakan fitur RFM yang ditransformasi `log1p` dan distandardisasi.
- Hierarchical Ward digunakan sebagai algoritma pembanding pada sampel deterministik maksimal 3.000 pelanggan. ID cluster Hierarchical tidak disamakan dengan ID K-Means.
- Tabel detail anggota segmen menampilkan Customer ID dan nilai RFM. Nama segmen merupakan interpretasi dari profil cluster, bukan label asli algoritma.
