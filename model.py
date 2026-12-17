"""Melatih dan membandingkan model. Jalankan langsung: python model.py"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from simulasi import FITUR, KELAS, buat_dataset

KOLOM = list(FITUR)
JADWAL = "Jadwal tetap (pembanding)"


def daftar_model():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(200, min_samples_leaf=5, n_jobs=-1, random_state=42),
    }


def latih_dan_evaluasi(df=None):
    """Data uji berisi toilet yang tidak pernah dilihat model saat latihan."""
    df = buat_dataset() if df is None else df
    latih_i, uji_i = next(GroupShuffleSplit(1, test_size=0.25, random_state=42)
                          .split(df, groups=df["toilet"]))
    latih, uji = df.iloc[latih_i], df.iloc[uji_i]

    kandidat = {n: (m, KOLOM) for n, m in daftar_model().items()}
    # Pembanding: hanya melihat jam, seperti jadwal pembersihan manual.
    kandidat[JADWAL] = (DecisionTreeClassifier(max_depth=2, random_state=42), ["jam_sejak_bersih"])

    model, matriks, tabel = {}, {}, []
    for nama, (m, kolom) in kandidat.items():
        cv = cross_val_score(m, latih[kolom], latih["label"], groups=latih["toilet"], cv=GroupKFold(5))
        m.fit(latih[kolom], latih["label"])
        pred = m.predict(uji[kolom])
        tabel.append({
            "Model": nama,
            "Akurasi validasi silang": cv.mean(),
            "Akurasi uji": accuracy_score(uji["label"], pred),
            "F1 makro": f1_score(uji["label"], pred, average="macro"),
            "Recall 'Harus dibersihkan'": recall_score(uji["label"], pred, labels=[2], average="macro"),
        })
        matriks[nama] = pd.DataFrame(confusion_matrix(uji["label"], pred, labels=[0, 1, 2]),
                                     index=[f"Asli: {k}" for k in KELAS],
                                     columns=[f"Prediksi: {k}" for k in KELAS])
        if nama != JADWAL:
            model[nama] = m
    info = {"n_latih": len(latih), "n_uji": len(uji), "toilet_uji": uji["toilet"].nunique(),
            "toilet_latih": latih["toilet"].nunique()}
    return model, pd.DataFrame(tabel).set_index("Model"), matriks, df, info


if __name__ == "__main__":
    _, tabel, matriks, df, info = latih_dan_evaluasi()
    print(info, "\n\nDistribusi label:\n", df["label"].map(dict(enumerate(KELAS))).value_counts(normalize=True).round(3))
    print("\n", tabel.round(3).to_string())
    for n, m in matriks.items():
        print(f"\n{n}\n{m.to_string()}")
