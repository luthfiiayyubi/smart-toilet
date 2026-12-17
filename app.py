import numpy as np
import pandas as pd
import streamlit as st

from agen import FASE, aktuator, tindakan
from model import KOLOM, latih_dan_evaluasi
from simulasi import FITUR, JAM_BUKA, JAM_TUTUP, KELAS, toilet_acak

st.set_page_config(page_title="Smart Toilet", page_icon="🚻", layout="wide")


@st.cache_resource(show_spinner="Melatih model...")
def siapkan():
    return latih_dan_evaluasi()


daftar, tabel, matriks, data, info = siapkan()


def prediksi(sensor):
    peluang = daftar[nama_model].predict_proba(pd.DataFrame([sensor])[KOLOM])[0]
    return int(peluang.argmax()), peluang


def tampilkan_status(kelas, teks):
    [st.success, st.warning, st.error][kelas](teks)


def mulai_ulang():
    rng = np.random.default_rng()
    st.session_state.rng = rng
    st.session_state.toilet = [toilet_acak(f"Toilet {i + 1}", rng) for i in range(4)]
    st.session_state.jam = JAM_BUKA
    st.session_state.hari = 1
    st.session_state.log = []


def catat(nama, kejadian):
    s = st.session_state
    s.log.insert(0, {"Waktu": f"Hari {s.hari}, {s.jam:02d}.00", "Toilet": nama, "Kejadian": kejadian})


def maju():
    s = st.session_state
    for t in s.toilet:
        t.maju_satu_jam(s.jam, s.rng)
    s.jam += 1
    for t in s.toilet:
        kelas, _ = prediksi(t.sensor)
        if kelas:
            catat(t.nama, tindakan(kelas))
    if s.jam >= JAM_TUTUP:
        s.jam, s.hari = JAM_BUKA, s.hari + 1
        for t in s.toilet:
            t.bersihkan(s.rng)
        catat("Semua", "Dibersihkan sebelum buka")


def bersihkan(i):
    t = st.session_state.toilet[i]
    t.bersihkan(st.session_state.rng)
    catat(t.nama, "Selesai dibersihkan petugas")


if "toilet" not in st.session_state:
    mulai_ulang()

with st.sidebar:
    nama_model = st.selectbox("Model AI", list(daftar))
    st.metric("Akurasi pada data uji", f"{tabel.loc[nama_model, 'Akurasi uji']:.1%}")
    st.caption("Semua data sensor berasal dari simulasi, bukan toilet sungguhan.")

st.title("Smart Toilet")
st.write("AI memperkirakan kapan toilet umum perlu dibersihkan dari bacaan sensornya.")
pantau, coba, evaluasi, tentang_data = st.tabs(["Pantau toilet", "Coba sensor", "Evaluasi model", "Data"])

with pantau:
    s = st.session_state
    a, b, c = st.columns([2, 1, 1], vertical_alignment="center")
    a.subheader(f"Hari {s.hari}, pukul {s.jam:02d}.00")
    b.button("Maju 1 jam", on_click=maju, type="primary", width="stretch")
    c.button("Mulai ulang", on_click=mulai_ulang, width="stretch")
    for i, (kolom, t) in enumerate(zip(st.columns(4), s.toilet)):
        with kolom.container(border=True):
            kelas, peluang = prediksi(t.sensor)
            st.markdown(f"**{t.nama}**")
            tampilkan_status(kelas, KELAS[kelas])
            st.write(f"Keyakinan model: {peluang[kelas]:.0%}")
            st.write(f"Pengguna: {t.sensor['jumlah_pengguna']}")
            st.write(f"Indeks sisa limbah: {t.sensor['kekeruhan']:.0f}")
            st.write(f"Terakhir dibersihkan: {t.sensor['jam_sejak_bersih']} jam lalu")
            st.button("Bersihkan", key=f"bersih{i}", on_click=bersihkan, args=(i,), width="stretch")
    st.subheader("Notifikasi petugas")
    if s.log:
        st.dataframe(pd.DataFrame(s.log), hide_index=True, width="stretch")
    else:
        st.write("Belum ada notifikasi. Tekan **Maju 1 jam** untuk menjalankan simulasi.")

with coba:
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader("Bacaan sensor")
        sensor = {
            "jumlah_pengguna": st.slider(FITUR["jumlah_pengguna"], 0, 100, 20),
            "durasi_duduk": st.slider(FITUR["durasi_duduk"], 0, 300, 55),
            "suhu": st.slider(FITUR["suhu"], 18.0, 36.0, 28.0),
            "volume_flush": st.slider(FITUR["volume_flush"], 2.0, 8.0, 6.0),
            "kekeruhan": st.slider(FITUR["kekeruhan"], 0, 100, 30),
            "jam_sejak_bersih": st.slider(FITUR["jam_sejak_bersih"], 0, 12, 3),
        }
        fase = st.radio("Kondisi pengguna", FASE, horizontal=True)
    with kanan:
        st.subheader("Keputusan")
        kelas, peluang = prediksi(sensor)
        tampilkan_status(kelas, f"{KELAS[kelas]}. {tindakan(kelas)}.")
        for k, p in zip(KELAS, peluang):
            st.progress(float(p), f"{k}: {p:.0%}")
        st.subheader("Aktuator")
        st.table(pd.DataFrame(aktuator(fase, sensor["suhu"]).items(), columns=["Aktuator", "Status"]).set_index("Aktuator"))
        st.caption("Status aktuator ditentukan oleh aturan, bukan oleh model AI.")

with evaluasi:
    st.write(f"Model dilatih dengan data {info['toilet_latih']} toilet ({info['n_latih']} baris) dan diuji pada "
             f"{info['toilet_uji']} toilet lain ({info['n_uji']} baris) yang belum pernah dilihatnya.")
    st.dataframe(tabel.style.format("{:.1%}"), width="stretch")
    st.caption("Jadwal tetap hanya memakai jam sejak dibersihkan, sebagai pembanding tanpa sensor. "
               "Angka ini berlaku untuk data simulasi dan belum membuktikan kinerja di toilet sungguhan.")
    st.subheader(f"Confusion matrix: {nama_model}")
    st.dataframe(matriks[nama_model], width="stretch")

with tentang_data:
    st.write("Dataset dibuat oleh `simulasi.py`. Asumsinya tertulis di bagian atas file itu dan bisa diubah.")
    tampil = data.assign(label=data["label"].map(dict(enumerate(KELAS))))
    st.bar_chart(tampil["label"].value_counts().reindex(KELAS), y_label="Jumlah baris", sort=False)
    st.dataframe(tampil.head(200), hide_index=True, width="stretch")
    st.download_button("Unduh dataset simulasi (CSV)", tampil.to_csv(index=False), "dataset_simulasi.csv", "text/csv")
