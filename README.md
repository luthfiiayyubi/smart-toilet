# Smart Toilet

Aplikasi simulasi yang memperkirakan kapan toilet umum perlu dibersihkan dari bacaan sensor.
**Semua data sensor adalah simulasi.** Belum ada data dari toilet sungguhan.

## Cara menjalankan

Butuh Python 3.10 atau lebih baru.

```
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di http://localhost:8501. Saat pertama dibuka, model dilatih selama beberapa detik.

## Cara memakai

- **Pantau toilet**: tekan *Maju 1 jam* untuk menjalankan simulasi 4 toilet. Tekan *Bersihkan* setelah petugas selesai.
- **Coba sensor**: geser nilai sensor untuk melihat keputusan AI dan status aktuator.
- **Evaluasi model**: perbandingan tiga model dengan jadwal pembersihan tetap.
- **Data**: lihat dan unduh dataset simulasi.
- Model AI dipilih di sidebar kiri.

## Isi file

| File | Isi |
|---|---|
| `app.py` | Tampilan Streamlit |
| `simulasi.py` | Simulator toilet dan pembuat dataset. Semua asumsi ada di bagian atas |
| `model.py` | Pelatihan dan evaluasi. Jalankan `python model.py` untuk melihat hasil di terminal |
| `agen.py` | Aturan aktuator (bukan machine learning) |

## Keterbatasan

- Laju pengguna, kecepatan kotor, noise sensor, dan ambang label adalah asumsi.
- Akurasi hanya berlaku untuk data simulasi.
- Aktuator hanya berupa status di layar.
