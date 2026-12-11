# Online Retail II Streamlit Deployment

Folder ini disiapkan sebagai satu folder aplikasi Streamlit.

## Isi
- `app.py`: aplikasi dashboard
- `requirements.txt`: dependency Python
- File CSV/CSV.GZ: data hasil preprocessing dan pemodelan yang dibaca oleh aplikasi

## Penting
Semua file CSV/CSV.GZ harus tetap berada satu folder dengan `app.py`.
Jangan mengubah nama file data tanpa memperbarui `DATA_FILES` pada `app.py`.

## Streamlit Community Cloud
Setelah folder ini diunggah ke root repository, atur Main file path menjadi:

`online_retail_streamlit_deployment/app.py`

Jangan mengubah `requirements.txt` dahulu. Log deployment sebelumnya menunjukkan masalah path `(1)/requirements.txt`, bukan kegagalan mengunduh package.
