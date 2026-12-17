"""Aturan aktuator sesuai PEAS. Bagian ini berbasis aturan, bukan machine learning."""
FASE = ["Kosong", "Pengguna mendekat", "Pengguna duduk", "Selesai dipakai"]
SUHU_DINGIN = 25


def aktuator(fase, suhu):
    return {
        "Tutup toilet": "Terbuka" if fase != "Kosong" else "Tertutup",
        "Pemanas dudukan": "Menyala" if fase == "Pengguna duduk" and suhu < SUHU_DINGIN else "Mati",
        "Bidet": "Menyala" if fase == "Selesai dipakai" else "Mati",
        "Pengering": "Menyala" if fase == "Selesai dipakai" else "Mati",
        "Flusher": "Menyiram" if fase == "Selesai dipakai" else "Siaga",
    }


def tindakan(kelas):
    return ["Tidak perlu tindakan",
            "Petugas diminta mengecek",
            "Petugas dipanggil untuk membersihkan"][kelas]
