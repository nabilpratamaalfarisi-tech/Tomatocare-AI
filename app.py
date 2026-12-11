import base64
import io
import json
import re
from datetime import datetime, timedelta, timezone
from html import escape

import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import load_model

# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="TomatoCare | Deteksi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="collapsed",
)

REPO_ID = "Nabilzk001/tomatocare-vgg16"
IMAGE_SIZE = (160, 160)
LOW_CONFIDENCE = 60.0

# Informasi per kondisi daun (dicocokkan lewat kata kunci pada nama kelas).
# severity: ok = sehat, warn = perlu dipantau, bad = perlu tindakan segera.
DISEASE_INFO = [
    ("healthy", "Daun sehat", "ok",
     "Tidak ditemukan tanda penyakit pada daun.",
     ["Lanjutkan penyiraman dan pemupukan rutin.",
      "Periksa tanaman secara berkala, terutama saat musim hujan."]),
    ("bacterial", "Bercak bakteri", "bad",
     "Disebabkan bakteri Xanthomonas. Muncul bercak kecil basah yang menggelap pada daun.",
     ["Pisahkan dan buang daun yang terinfeksi.",
      "Hindari menyiram dari atas agar daun tidak basah.",
      "Gunakan bakterisida berbahan tembaga sesuai anjuran."]),
    ("early", "Hawar daun awal", "warn",
     "Disebabkan jamur Alternaria. Bercak cokelat berpola cincin, biasanya mulai dari daun bawah.",
     ["Buang daun bawah yang terinfeksi.",
      "Jaga jarak tanam agar sirkulasi udara baik.",
      "Semprot fungisida sesuai petunjuk kemasan."]),
    ("late", "Hawar daun lambat", "bad",
     "Disebabkan Phytophthora infestans. Menyebar cepat saat lembap dan dingin.",
     ["Segera singkirkan tanaman yang parah.",
      "Kurangi kelembapan dan hindari genangan.",
      "Gunakan fungisida protektif sebelum penyakit meluas."]),
    ("mold", "Jamur daun", "warn",
     "Muncul bercak kuning di atas daun dan lapisan jamur keabuan di bawahnya.",
     ["Turunkan kelembapan dan perbaiki ventilasi.",
      "Buang daun terinfeksi dan jangan dijadikan kompos."]),
    ("septoria", "Bercak daun Septoria", "warn",
     "Banyak bercak kecil bundar berpusat abu-abu dengan tepi gelap.",
     ["Buang daun bergejala dan bersihkan sisa tanaman.",
      "Lakukan rotasi tanaman dan gunakan fungisida bila perlu."]),
    ("spider", "Tungau laba-laba", "warn",
     "Hama kecil yang menghisap cairan daun hingga muncul bintik kuning dan jaring halus.",
     ["Semprot air bertekanan pada bagian bawah daun.",
      "Gunakan akarisida atau sabun insektisida bila serangan berat."]),
    ("target", "Bercak target", "warn",
     "Disebabkan jamur Corynespora. Bercak cokelat dengan lingkaran konsentris.",
     ["Buang daun terinfeksi dan jaga kebersihan lahan.",
      "Aplikasikan fungisida sesuai anjuran."]),
    ("curl", "Virus keriting kuning", "bad",
     "Ditularkan kutu kebul. Daun mengeriting, menguning, dan tanaman kerdil.",
     ["Cabut tanaman yang terinfeksi parah.",
      "Kendalikan kutu kebul dengan perangkap kuning atau insektisida."]),
    ("mosaic", "Virus mosaik", "bad",
     "Daun berpola belang hijau muda dan tua serta tampak keriput.",
     ["Cabut dan musnahkan tanaman terinfeksi.",
      "Cuci tangan dan alat sebelum berpindah ke tanaman lain."]),
]

SEVERITY = {
    "ok": ("Kondisi baik", "#1F7A4D", "#E6F4EC"),
    "warn": ("Perlu dipantau", "#9A6A12", "#FBF1DC"),
    "bad": ("Perlu tindakan", "#B3321F", "#FBE7E3"),
}


# =====================================================
# TAMPILAN
# =====================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Public+Sans:wght@400;500;600;700&display=swap');

:root {
    --ink: #17261F;
    --muted: #5F6E66;
    --line: #DCE3DE;
    --paper: #F5F7F5;
    --forest: #14452F;
    --leaf: #1F7A4D;
    --tomato: #D2402B;
}

.stApp { background: var(--paper); color: var(--ink); font-family: 'Public Sans', sans-serif; }
.stApp p, .stApp li, .stApp label, .stApp small, .stMarkdown,
[data-testid="stFileUploader"] button { font-family: 'Public Sans', sans-serif; }

/* Pertahankan font ikon bawaan Streamlit agar tidak tampil sebagai teks */
span[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded,
[data-testid="stExpander"] summary svg + span, [data-testid="stFileUploader"] button span[data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}
.block-container { max-width: 1160px; padding-top: 0; padding-bottom: 3rem; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, h4 { font-family: 'Fraunces', serif !important; color: var(--forest) !important; letter-spacing: -0.01em; }

/* Navigasi */
.nav { display: flex; align-items: center; justify-content: space-between;
       padding: 18px 0; border-bottom: 1px solid var(--line); margin-bottom: 40px; }
.logo { font-family: 'Fraunces', serif; font-weight: 700; font-size: 22px; color: var(--forest); }
.logo span { color: var(--tomato); }
.nav-meta { color: var(--muted); font-size: 13px; }

/* Hero */
.hero h1 { font-size: clamp(36px, 5vw, 56px); line-height: 1.08; margin: 0 0 18px; max-width: 700px; }
.hero p { color: var(--muted); font-size: 17px; line-height: 1.65; max-width: 560px; margin: 0 0 26px; }
.hero-tags { display: flex; gap: 8px; flex-wrap: wrap; }
.tag { border: 1px solid var(--line); background: #fff; color: var(--forest);
       padding: 6px 12px; border-radius: 999px; font-size: 13px; font-weight: 500; }
.tag b { color: var(--tomato); font-weight: 600; }

/* Langkah */
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; margin: 44px 0 48px;
         border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.step { padding: 22px 24px 22px 0; }
.step + .step { padding-left: 24px; border-left: 1px solid var(--line); }
.step-n { font-family: 'Fraunces', serif; color: var(--tomato); font-size: 20px; font-weight: 700; }
.step-t { font-weight: 600; margin: 4px 0 4px; color: var(--ink); }
.step-d { color: var(--muted); font-size: 14px; line-height: 1.55; }

/* Judul bagian */
.section-title { font-family: 'Fraunces', serif; font-size: 28px; font-weight: 700; color: var(--forest); margin: 0 0 6px; }
.section-desc { color: var(--muted); font-size: 15px; margin-bottom: 18px; }

/* Panel */
.st-key-upload_panel, .st-key-result_panel {
    background: #fff; border: 1px solid var(--line); border-radius: 12px;
    padding: 24px 24px 28px; box-sizing: border-box; overflow: hidden;
}
.st-key-upload_panel h4, .st-key-result_panel h4 { margin: 0 0 4px; padding: 0; }
.actions li { font-size: 14px !important; line-height: 1.7; margin-bottom: 4px; }
.note { margin-bottom: 0; }

/* Uploader */
[data-testid="stFileUploader"] section {
    background: #FAFBFA; border: 1.5px dashed #B5C4BA; border-radius: 10px; padding: 18px;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--leaf); background: #F2F8F4; }
[data-testid="stFileUploader"] button {
    border-radius: 8px; background: #fff !important; color: var(--forest) !important;
    border: 1px solid #C8D6C8 !important;
}
[data-testid="stFileUploader"] button:hover { border-color: var(--leaf) !important; background: #F2F8F4 !important; }
[data-testid="stFileUploader"] section, [data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span { color: var(--ink); }
div.stButton { margin-top: 16px; }

/* Tombol */
div.stButton > button {
    background: var(--forest); color: #fff !important; border: 1px solid var(--forest);
    border-radius: 8px; min-height: 48px; font-weight: 600; font-size: 15px;
}
div.stButton > button:hover { background: var(--leaf); border-color: var(--leaf); }
div.stButton > button:focus-visible { outline: 3px solid rgba(31,122,77,.35); outline-offset: 2px; }
div.stButton > button:disabled { background: #E3E8E5; border-color: #E3E8E5; color: #8A978F !important; }

/* Kondisi kosong */
.empty { border: 1px dashed var(--line); background: #FAFBFA; border-radius: 10px;
         padding: 44px 20px; text-align: center; }
.empty-t { font-weight: 600; color: var(--forest); }
.empty-d { color: var(--muted); font-size: 14px; margin-top: 6px; }

/* Laporan hasil */
.r-top { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.r-label { color: var(--muted); font-size: 13px; }
.chip { padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.r-name { font-family: 'Fraunces', serif; font-size: 34px; font-weight: 700; color: var(--forest);
          line-height: 1.15; margin: 2px 0 10px; overflow-wrap: anywhere; }
.r-desc { color: var(--ink); font-size: 15px; line-height: 1.65; margin-bottom: 20px; }

.conf { margin-bottom: 22px; }
.conf-row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.conf-k { color: var(--muted); font-size: 13px; }
.conf-v { font-family: 'Fraunces', serif; font-size: 26px; font-weight: 700; color: var(--forest); }
.bar { height: 8px; background: #E7ECE8; border-radius: 99px; overflow: hidden; }
.bar > div { height: 100%; background: var(--leaf); border-radius: 99px; }

.sub { font-weight: 600; color: var(--forest); margin: 4px 0 10px; font-size: 15px; }
.alt { display: grid; grid-template-columns: 1fr 52px; gap: 4px 10px; align-items: center; margin-bottom: 8px; font-size: 14px; }
.alt .bar { grid-column: 1 / -1; height: 5px; }
.alt .bar > div { background: #9DB8A8; }
.alt-p { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }

.actions { margin: 6px 0 0; padding-left: 18px; color: var(--ink); font-size: 14px; line-height: 1.7; }

.note { background: #FBF6EA; border-left: 3px solid #D9A441; border-radius: 6px;
        padding: 12px 14px; color: #6B5320; font-size: 13px; line-height: 1.6; margin-top: 18px; }
.warn-low { background: #FBE7E3; border-left: 3px solid var(--tomato); color: #7A241A;
            border-radius: 6px; padding: 12px 14px; font-size: 13px; line-height: 1.6; margin-bottom: 18px; }

/* Riwayat */
.h-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; margin-top: 6px; }
.h-card { display: flex; gap: 14px; align-items: center; background: #fff; border: 1px solid var(--line);
          border-radius: 12px; padding: 12px; min-width: 0; }
.h-card img { width: 72px; height: 72px; border-radius: 8px; object-fit: cover; flex-shrink: 0; background: #E7ECE8; }
.h-body { min-width: 0; flex: 1; }
.h-title { font-weight: 600; color: var(--forest); font-size: 15px; margin-bottom: 4px;
           white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.h-meta { color: var(--ink); font-size: 13px; margin-top: 6px; font-variant-numeric: tabular-nums; }
.h-file { color: var(--muted); font-size: 12px; margin-top: 2px;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-clear_history button { background: #fff; color: var(--forest) !important; border: 1px solid var(--line); min-height: 40px; }
.st-key-clear_history button:hover { background: #FBE7E3; border-color: var(--tomato); color: var(--tomato) !important; }

[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 10px; background: #fff; }

.footer { text-align: center; color: #86948B; font-size: 12px; padding: 36px 0 4px; }

@media (max-width: 760px) {
    .steps { grid-template-columns: 1fr; }
    .step, .step + .step { padding: 16px 0; border-left: none; }
    .step + .step { border-top: 1px solid var(--line); }
    .nav-meta { display: none; }
    .r-name { font-size: 28px; }
}
</style>
""",
    unsafe_allow_html=True,
)


def html(markup: str) -> None:
    """Render HTML tanpa indentasi agar tidak dianggap blok kode oleh Markdown."""
    st.markdown(re.sub(r"\n\s*", " ", markup.strip()), unsafe_allow_html=True)


# =====================================================
# MODEL
# =====================================================

WIB = timezone(timedelta(hours=7))
MAX_HISTORY = 12

if "history" not in st.session_state:
    st.session_state.history = []


def make_thumb(img, size=144):
    """Buat thumbnail persegi (base64 JPEG) untuk kartu riwayat."""
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    thumb = img.crop((left, top, left + s, top + s)).resize((size, size))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


@st.cache_resource
def load_tomato_model():
    model_path = hf_hub_download(repo_id=REPO_ID, filename="tomato_vgg16_final.keras")
    return load_model(model_path)


@st.cache_data
def load_classes():
    class_path = hf_hub_download(repo_id=REPO_ID, filename="class_names.json")
    with open(class_path, "r", encoding="utf-8") as f:
        classes = json.load(f)
    if not isinstance(classes, list) or len(classes) != 10:
        raise ValueError("Daftar kelas harus berisi 10 kelas.")
    return classes


def predict_image(image, model, classes, top_k=3):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    array = preprocess_input(array)

    probs = model.predict(array, verbose=0)[0]
    if len(probs) != len(classes):
        raise ValueError("Output model dan daftar kelas tidak cocok.")

    order = np.argsort(probs)[::-1][:top_k]
    return [(str(classes[i]), float(probs[i] * 100)) for i in order]


def format_class(name):
    return str(name).replace("_", " ").replace("-", " ").title()


def lookup_info(class_name):
    key = str(class_name).lower()
    for kw, title, sev, desc, actions in DISEASE_INFO:
        if kw in key:
            return title, sev, desc, actions
    return format_class(class_name), "warn", "Informasi detail untuk kelas ini belum tersedia.", [
        "Periksa tanaman secara langsung.",
        "Konsultasikan dengan penyuluh pertanian setempat.",
    ]


# =====================================================
# HEADER & HERO
# =====================================================

html("""
<div class="nav">
    <div class="logo">Tomato<span>Care</span></div>
    <div class="nav-meta">Deteksi penyakit daun tomat dengan AI</div>
</div>

<div class="hero">
    <h1>Kenali penyakit daun tomat sebelum menyebar.</h1>
    <p>Unggah satu foto daun dan dapatkan hasil klasifikasi, tingkat keyakinan,
    serta langkah penanganan awal dalam hitungan detik.</p>
    <div class="hero-tags">
        <span class="tag"><b>10</b> kondisi daun</span>
        <span class="tag">Model VGG16</span>
        <span class="tag">Gambar JPG &amp; PNG</span>
    </div>
</div>

<div class="steps">
    <div class="step">
        <div class="step-n">1</div>
        <div class="step-t">Foto daun</div>
        <div class="step-d">Ambil foto satu daun dengan cahaya cukup dan latar sederhana.</div>
    </div>
    <div class="step">
        <div class="step-n">2</div>
        <div class="step-t">Unggah gambar</div>
        <div class="step-d">Pilih file di bawah, lalu tekan Analisis daun.</div>
    </div>
    <div class="step">
        <div class="step-n">3</div>
        <div class="step-t">Baca hasilnya</div>
        <div class="step-d">Lihat kondisi daun, tingkat keyakinan, dan saran penanganan.</div>
    </div>
</div>

<div class="section-title">Periksa daun tomat</div>
<div class="section-desc">Gunakan foto yang fokus dan menampilkan daun secara utuh.</div>
""")

upload_col, result_col = st.columns(2, gap="large")


# =====================================================
# UNGGAH
# =====================================================

with upload_col:
    with st.container(key="upload_panel"):
        st.markdown("#### Foto daun")
        uploaded_file = st.file_uploader(
            "Unggah gambar daun",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        image = None
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Pratinjau foto", use_container_width=True)
            except Exception:
                st.error("File tidak dapat dibaca. Unggah ulang gambar dalam format JPG atau PNG.")
                image = None
        else:
            html("""
            <div class="empty">
                <div class="empty-t">Belum ada foto</div>
                <div class="empty-d">Seret file ke sini atau pilih dari perangkat Anda (JPG, JPEG, PNG).</div>
            </div>
            """)

        analyze = st.button("Analisis daun", use_container_width=True, disabled=image is None)


# =====================================================
# HASIL
# =====================================================

with result_col:
    with st.container(key="result_panel"):
        st.markdown("#### Hasil analisis")

        if analyze and image is not None:
            try:
                with st.spinner("Menganalisis gambar..."):
                    model = load_tomato_model()
                    classes = load_classes()
                    top = predict_image(image, model, classes)

                best_class, confidence = top[0]
                title, sev, desc, actions = lookup_info(best_class)
                sev_label, sev_fg, sev_bg = SEVERITY[sev]

                st.session_state.history.insert(0, {
                    "thumb": make_thumb(image),
                    "title": title,
                    "sev": sev,
                    "conf": confidence,
                    "file": uploaded_file.name,
                    "time": datetime.now(WIB).strftime("%d %b %Y, %H:%M") + " WIB",
                })
                del st.session_state.history[MAX_HISTORY:]

                low_html = ""
                if confidence < LOW_CONFIDENCE:
                    low_html = (
                        '<div class="warn-low"><b>Keyakinan rendah.</b> '
                        "Coba foto ulang dengan pencahayaan lebih baik dan daun lebih dekat ke kamera.</div>"
                    )

                alts = "".join(
                    f'<div class="alt"><span>{format_class(n)}</span>'
                    f'<span class="alt-p">{p:.1f}%</span>'
                    f'<div class="bar"><div style="width:{min(max(p, 0), 100):.1f}%"></div></div></div>'
                    for n, p in top[1:]
                )
                steps_html = "".join(f"<li>{a}</li>" for a in actions)

                html(f"""
                {low_html}
                <div class="r-top">
                    <span class="r-label">Kondisi terdeteksi</span>
                    <span class="chip" style="color:{sev_fg};background:{sev_bg}">{sev_label}</span>
                </div>
                <div class="r-name">{title}</div>
                <div class="r-desc">{desc}</div>

                <div class="conf">
                    <div class="conf-row">
                        <span class="conf-k">Tingkat keyakinan model</span>
                        <span class="conf-v">{confidence:.1f}%</span>
                    </div>
                    <div class="bar"><div style="width:{min(max(confidence, 0), 100):.1f}%"></div></div>
                </div>

                <div class="sub">Kemungkinan lain</div>
                {alts}

                <div class="sub" style="margin-top:18px">Langkah awal yang disarankan</div>
                <ul class="actions">{steps_html}</ul>

                <div class="note">Hasil ini berasal dari prediksi model dan bukan diagnosis pasti.
                Pastikan dengan memeriksa tanaman secara langsung atau bertanya kepada penyuluh pertanian.</div>
                """)

            except Exception as error:
                st.error("Analisis gagal. Periksa koneksi internet lalu coba lagi.")
                with st.expander("Detail kesalahan"):
                    st.exception(error)
        else:
            html("""
            <div class="empty">
                <div class="empty-t">Hasil akan muncul di sini</div>
                <div class="empty-d">Unggah foto daun lalu tekan Analisis daun.</div>
            </div>
            """)


# =====================================================
# TENTANG & FOOTER
# =====================================================

# =====================================================
# RIWAYAT
# =====================================================

st.write("")
head_l, head_r = st.columns([5, 1], vertical_alignment="center")
with head_l:
    html("""
    <div class="section-title">Riwayat analisis</div>
    <div class="section-desc" style="margin-bottom:0">Hasil pemeriksaan terakhir pada sesi ini (maksimal 12).</div>
    """)
with head_r:
    if st.button("Hapus riwayat", key="clear_history", use_container_width=True,
                 disabled=not st.session_state.history):
        st.session_state.history = []
        st.rerun()

if st.session_state.history:
    cards = ""
    for e in st.session_state.history:
        label, fg, bg = SEVERITY[e["sev"]]
        cards += (
            '<div class="h-card">'
            f'<img src="data:image/jpeg;base64,{e["thumb"]}" alt="">'
            '<div class="h-body">'
            f'<div class="h-title">{escape(e["title"])}</div>'
            f'<span class="chip" style="color:{fg};background:{bg}">{label}</span>'
            f'<div class="h-meta">Keyakinan {e["conf"]:.1f}% &middot; {e["time"]}</div>'
            f'<div class="h-file">{escape(e["file"])}</div>'
            "</div></div>"
        )
    html(f'<div class="h-grid">{cards}</div>')
else:
    html("""
    <div class="empty" style="margin-top:12px">
        <div class="empty-t">Belum ada riwayat</div>
        <div class="empty-d">Hasil analisis akan tersimpan di sini setelah Anda memeriksa daun.</div>
    </div>
    """)

st.write("")
with st.expander("Tentang TomatoCare"):
    st.write(
        """
        **TomatoCare** membantu mengenali kemungkinan penyakit pada daun tomat
        menggunakan model klasifikasi gambar yang mengelompokkan foto ke dalam 10 kondisi daun.

        **Teknologi:** Python, Streamlit, TensorFlow/Keras, VGG16 (CNN),
        dan Hugging Face Model Repository.
        """
    )

html("""
<div class="footer">TomatoCare · Deteksi kesehatan daun tomat<br>© 2026 TomatoCare. Hak cipta dilindungi.</div>
""")
