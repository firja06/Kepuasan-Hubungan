"""Jalankan dengan python -m streamlit run app.py di folder hasil ekstraksi."""
from pathlib import Path
import json
import platform
import math
from importlib.metadata import version

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Estimasi RAS", page_icon="📊", layout="centered")


@st.cache_resource
def load_model(path, modified):
    # Hanya buka artefak tepercaya yang dibuat oleh notebook pendamping.
    return joblib.load(path)


def show_score(value):
    return f"{value:.2f}".replace(".", ",")


def mlq_scores(answers):
    presence = sum(answers[i] for i in (1, 4, 5, 6)) + 8 - answers[9]
    search = sum(answers[i] for i in (2, 3, 7, 8, 10))
    return presence, search


st.markdown("### RAS  /  MLQ")
st.title("Estimasi kepuasan hubungan")
st.write("Gunakan skor kebermaknaan hidup untuk memperkirakan skor Relationship Assessment Scale (RAS).")
metadata = ROOT / "metadata.json"
artifact = ROOT / "model_ras.joblib"
if not (metadata.is_file() and artifact.is_file()):
    st.error("Ekstrak paket dari notebook. Letakkan metadata.json dan model_ras.joblib di folder yang sama dengan app.py.")
    st.stop()
try:
    info = json.loads(metadata.read_text(encoding="utf-8"))
    if info["features"] != ["Perempuan", "LDR", "Presence", "Search"]:
        raise ValueError("Fitur berbeda")
    if not all(isinstance(info[k], str) and info[k] for k in ("python", "model", "test_note")):
        raise ValueError("Deskripsi model tidak lengkap")
    if not isinstance(info["versions"]["scikit-learn"], str) or not (0 < info["n_test"] < info["n"]):
        raise ValueError("Versi atau ukuran sampel tidak valid")
    for key in ("Presence", "Search"):
        low, high = info["ranges"][key]
        if not 5 <= low <= high <= 35:
            raise ValueError("Rentang tidak valid")
    if not info["cv"] or not isinstance(info["rare_mlq"], list):
        raise ValueError("Ringkasan tidak lengkap")
    for record in [*info["cv"], info["test"], info["baseline"]]:
        if not isinstance(record["Model"], str) or not all(
            math.isfinite(record[k]) for k in ("MAE", "RMSE", "R2")
        ):
            raise ValueError("Metrik tidak valid")
except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
    st.error("Metadata model rusak atau tidak sesuai. Ekstrak ulang semua berkas dari ZIP hasil eksekusi yang sama.")
    st.stop()
if version("scikit-learn") != info["versions"]["scikit-learn"]:
    st.error("Versi scikit-learn berbeda. Pasang requirements.txt dari paket yang sama dengan model.")
    st.stop()
if platform.python_version_tuple()[:2] != tuple(info["python"].split(".")[:2]):
    st.warning("Model dilatih dengan Python " + info["python"] + ". Gunakan versi mayor dan minor yang sama bila terjadi kendala.")
try:
    model = load_model(artifact, artifact.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Model gagal dibuka. Periksa paket dan versi dependensi. {exc}")
    st.stop()

st.caption(f'{info["model"]} · {info["n"]} responden · Usia 18–25 tahun di Indonesia')
mode = st.radio("Data MLQ yang tersedia", ["Dua skor subskala", "Sepuluh jawaban MLQ"], horizontal=True)
gender_codes = {"Laki-laki": 0, "Perempuan": 1}
distance_codes = {"Jarak dekat": 0, "Jarak jauh (LDR)": 1}

def remember(key):
    st.session_state[key] = st.session_state["input_" + key]


def score_input(column, label, key, minimum, maximum):
    # Nilai setiap mode tersimpan terpisah selama sesi ini.
    widget = "input_" + key
    if widget not in st.session_state:
        st.session_state[widget] = st.session_state.get(key)
    return column.number_input(label, minimum, maximum, value=None, step=1,
                               key=widget, on_change=remember, args=(key,))


left, right = st.columns(2)
gender = left.selectbox("Jenis kelamin", list(gender_codes), index=None, placeholder="Pilih kategori")
distance = right.selectbox("Jarak hubungan", list(distance_codes), index=None, placeholder="Pilih kategori")
if mode == "Dua skor subskala":
    st.caption("Masukkan total tiap subskala (5–35). Pastikan MLQ09 sudah dibalik saat menghitung Presence.")
    left, right = st.columns(2)
    presence = score_input(left, "Keberadaan makna (Presence)", "presence", 5, 35)
    search = score_input(right, "Pencarian makna (Search)", "search", 5, 35)
else:
    st.caption("Salin jawaban asli MLQ01–MLQ10 dari kuesioner, masing-masing 1–7. Aplikasi membalik MLQ09 secara otomatis.")
    answers = {}
    for pair in range(5):
        for offset, col in enumerate(st.columns(2)):
            i = 2 * pair + offset + 1
            answers[i] = score_input(col, f"MLQ{i:02d}", f"mlq{i}", 1, 7)
    presence, search = (None, None) if None in answers.values() else mlq_scores(answers)
submitted = st.button("Hitung estimasi", type="primary")

if submitted:
    if None in (gender, distance, presence, search):
        st.warning("Lengkapi semua isian sebelum menghitung estimasi.")
    else:
        row = {"Perempuan": gender_codes[gender], "LDR": distance_codes[distance],
               "Presence": presence, "Search": search}
        data = pd.DataFrame([row], columns=info["features"])
        estimate = float(model.predict(data)[0])
        with st.container(border=True):
            st.metric("Perkiraan skor RAS", show_score(estimate) + " / 35")
            st.progress(max(0.0, min(1.0, (estimate - 7) / 28)))
            st.caption(f"Rentang RAS 7–35 · Presence {presence} · Search {search}")
            st.write(f'Pada {info["n_test"]} responden uji, rata-rata selisih absolut estimasi dan skor asli sebesar **{show_score(info["test"]["MAE"])} poin**. Kesalahan individu bisa lebih besar.')
            st.caption(f'Jika selalu menggunakan median data latih, rata-rata kesalahan absolutnya '
                       f'{show_score(info["baseline"]["MAE"])} poin. R² model pada data uji sebesar '
                       f'{show_score(info["test"]["R2"])}.')
            st.write(info["test_note"])
            if any(not info["ranges"][key][0] <= row[key] <= info["ranges"][key][1]
                   for key in ("Presence", "Search")):
                st.warning("Ada skor MLQ di luar rentang yang ditemukan pada sampel. Estimasi ini perlu ditafsirkan dengan hati-hati.")
            elif [int(presence), int(search)] in info["rare_mlq"]:
                st.warning("Kombinasi dua skor MLQ ini jarang terwakili dalam sampel. Estimasi perlu ditafsirkan dengan hati-hati.")
            if not 7 <= estimate <= 35:
                st.warning("Estimasi berada di luar rentang skala RAS. Jangan gunakan sebagai skor yang valid.")

with st.expander("Cara menghitung skor dan membaca evaluasi"):
    st.markdown("""
**Presence** = MLQ01 + MLQ04 + MLQ05 + MLQ06 + (8 − MLQ09)

**Search** = MLQ02 + MLQ03 + MLQ07 + MLQ08 + MLQ10

Skor RAS yang lebih besar menunjukkan kepuasan yang lebih tinggi menurut skala ini.
Aplikasi tidak menetapkan kategori rendah, sedang, atau tinggi.
""")
    st.caption("Peringatan kombinasi memakai jarak ke tetangga kelima pada dua skor MLQ yang telah distandardisasi. Ambangnya adalah persentil ke-95 jarak antarsampel. Ini hanya penanda eksploratif.")
    if info["model"] == "SVR (RBF)":
        st.caption("Untuk masukan yang sangat jauh dari data latih, estimasi SVR dapat mendekati nilai konstan. Skor yang tampak biasa belum tentu akurat.")
    st.write("Perbandingan model pada validasi silang 5 lipatan dengan 3 pengulangan")
    st.dataframe(pd.DataFrame(info["cv"]).set_index("Model").round(3))
    st.write("Evaluasi pada data uji terpisah")
    st.dataframe(pd.DataFrame([info["test"], info["baseline"]]).set_index("Model").round(3))
    st.caption("MAE dan RMSE yang lebih kecil lebih baik. R² yang lebih besar lebih baik. Model dipilih berdasarkan MAE validasi silang lalu dilatih ulang pada seluruh sampel.")
st.caption("Untuk pembelajaran. Estimasi ini tidak menentukan kualitas hubungan seseorang dan tidak menggantikan pengisian RAS. Aplikasi tidak menyimpan jawaban ke file.")
