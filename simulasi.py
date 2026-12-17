"""Simulator toilet umum. SEMUA DATA DI SINI ADALAH SIMULASI, bukan hasil pengukuran.

Ide utamanya: setiap toilet punya tingkat kotor asli (0-100) yang TIDAK bisa dilihat AI.
AI hanya menerima bacaan sensor yang mengandung noise. Label berasal dari penilaian
"petugas" terhadap tingkat kotor asli, jadi model tidak sekadar menyalin rumus label.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KELAS = ["Bersih", "Perlu dicek", "Harus dibersihkan"]
FITUR = {
    "jumlah_pengguna": "Pengguna sejak dibersihkan",      # sensor keberadaan
    "durasi_duduk": "Total durasi duduk (menit)",         # sensor berat
    "suhu": "Suhu ruangan (°C)",                          # sensor suhu
    "volume_flush": "Volume flush terakhir (liter)",      # sensor air
    "kekeruhan": "Indeks sisa limbah (0-100)",            # sensor kondisi limbah
    "jam_sejak_bersih": "Jam sejak dibersihkan",          # jam sistem
}

# Asumsi simulasi. Ubah di sini kalau kelompok punya data lapangan yang lebih baik.
JAM_BUKA, JAM_TUTUP = 6, 22
JAM_RAMAI = {7, 8, 12, 13, 17, 18}
AMBANG_CEK, AMBANG_KOTOR = 35, 65
NOISE_KEKERUHAN = 10.0
NOISE_PETUGAS = 6.0


@dataclass
class Toilet:
    nama: str
    laju: float            # rata-rata pengguna per jam
    faktor_kotor: float    # seberapa cepat kotor, tidak diketahui AI
    kotor: float = 3.0
    mampet: bool = False
    sensor: dict = field(default_factory=dict)

    def bersihkan(self, rng):
        self.kotor = rng.uniform(0, 8)
        self.mampet = False
        self.sensor = dict(jumlah_pengguna=0, durasi_duduk=0.0, suhu=27.0,
                           volume_flush=6.0, kekeruhan=self._baca_kekeruhan(rng),
                           jam_sejak_bersih=0)

    def _baca_kekeruhan(self, rng):
        return float(np.clip(0.8 * self.kotor + rng.normal(5, NOISE_KEKERUHAN), 0, 100))

    def maju_satu_jam(self, jam, rng):
        """Simulasikan satu jam pemakaian, lalu perbarui bacaan sensor."""
        s = self.sensor
        suhu = 27 + 4 * np.sin((jam - 8) / 14 * np.pi) + rng.normal(0, 0.8)
        pengguna = int(rng.poisson(self.laju * (1.8 if jam in JAM_RAMAI else 0.8)))
        if pengguna and rng.random() < 0.01:
            self.mampet = True
        tambahan = rng.gamma(2.0, 0.8, pengguna).sum() * self.faktor_kotor
        tambahan *= 1 + 0.03 * max(suhu - 27, 0)
        tambahan *= 2 if self.mampet else 1
        self.kotor = min(100.0, self.kotor + tambahan)

        duduk = rng.binomial(pengguna, 0.55)
        s["jumlah_pengguna"] += pengguna
        s["durasi_duduk"] += float(rng.gamma(4.0, 1.3, duduk).sum())
        s["suhu"] = float(suhu)
        if pengguna:
            s["volume_flush"] = float(rng.normal(3.8 if self.mampet else 6.0, 0.5))
        s["kekeruhan"] = self._baca_kekeruhan(rng)
        s["jam_sejak_bersih"] += 1

    def penilaian_petugas(self, rng):
        nilai = self.kotor + rng.normal(0, NOISE_PETUGAS)
        return 0 if nilai < AMBANG_CEK else 1 if nilai < AMBANG_KOTOR else 2


def toilet_acak(nama, rng):
    t = Toilet(nama, laju=rng.uniform(2, 9), faktor_kotor=rng.uniform(0.6, 1.5))
    t.bersihkan(rng)
    return t


def buat_dataset(n_toilet=40, n_hari=14, seed=42):
    rng = np.random.default_rng(seed)
    baris = []
    for i in range(n_toilet):
        t = toilet_acak(f"T{i + 1:02d}", rng)
        for hari in range(n_hari):
            t.bersihkan(rng)
            jadwal = rng.integers(3, 11)
            for jam in range(JAM_BUKA, JAM_TUTUP):
                t.maju_satu_jam(jam, rng)
                baris.append({"toilet": t.nama, "hari": hari + 1, "jam": jam,
                              **t.sensor, "label": t.penilaian_petugas(rng)})
                if t.sensor["jam_sejak_bersih"] >= jadwal:
                    t.bersihkan(rng)
                    jadwal = rng.integers(3, 11)
    return pd.DataFrame(baris)
