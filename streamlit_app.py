"""Deepfake image detection: web demo.   Run:  streamlit run streamlit_app.py"""
import base64
import io
from pathlib import Path

import streamlit as st
from PIL import Image

from predict import fake_score, load_model

HERE = Path(__file__).resolve().parent
EXAMPLES = ["fake_1.jpg", "real_1.jpg", "fake_2.jpg", "real_2.jpg"]

st.set_page_config(page_title="Deepfake Image Detection", page_icon="🔍", layout="wide")
st.html("""<style>
.block-container {max-width: 1200px; padding-top: 3.5rem; padding-bottom: 1rem}
.head {text-align: center; color: #10213D; font-weight: 700}
.head h1 {font-size: 2.4rem; font-weight: 800; line-height: 1.15; margin: 0 0 .4rem; padding: 0; color: #15488A}
.ring {width: 210px; height: 210px; border-radius: 50%; margin: 10px auto; display: flex;
       align-items: center; justify-content: center}
.hole {width: 160px; height: 160px; border-radius: 50%; background: #fff; display: flex; flex-direction: column;
       align-items: center; justify-content: center; color: #10213D; font-weight: 700}
.hole b {font-size: 2.7rem; line-height: 1.1}
.verdict {width: fit-content; margin: 14px auto; padding: 8px 38px; border-radius: 99px; color: #fff;
          font-size: 1.7rem; font-weight: 800}
.note {text-align: center; color: #10213D; font-weight: 600}
</style>""")


@st.cache_resource(show_spinner="Loading the network...")
def get_model():
    return load_model()                                  # loaded once, shared by all visitors


def show(image_bytes, width="100%"):
    """HTML for one picture, made smaller and built into the page itself (no separate file to load)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    img.thumbnail((500, 500))
    out = io.BytesIO()
    img.save(out, "PNG")
    data = base64.b64encode(out.getvalue()).decode()
    return f'<img src="data:image/png;base64,{data}" style="width:{width};border-radius:8px;display:block;margin:auto">'


def use_upload():
    f = st.session_state[f"up{st.session_state.n}"]
    st.session_state.photo = f.getvalue() if f else None
    st.session_state.truth = None


def use_example(name):
    st.session_state.photo = (HERE / "examples" / name).read_bytes()
    st.session_state.truth = "Fake" if name.startswith("fake") else "Real"
    st.session_state.n += 1                              # a new key empties the upload box


def clear():
    st.session_state.photo = st.session_state.truth = None
    st.session_state.n += 1


for key, value in {"photo": None, "truth": None, "n": 0}.items():
    st.session_state.setdefault(key, value)

# ----- header -----
st.html(show((HERE / "logo.png").read_bytes(), width="270px"))
st.html("""<div class="head"><h1>Deepfake Image Detection with a CNN Built from Scratch</h1>
Arqam Javed (24k-8055)<br>Deep Learning for Data Science (DS5006), FAST-NUCES Karachi</div>""")

left, right = st.columns(2, gap="large")

# ----- left: choose a photo -----
with left.container(border=True):
    st.markdown("#### 1. Choose a face photo")
    st.file_uploader("Upload a face photo (JPG or PNG)", type=["jpg", "jpeg", "png"],
                     key=f"up{st.session_state.n}", on_change=use_upload)
    st.markdown("**Or try a test photo**")
    for i, (col, name) in enumerate(zip(st.columns(4), EXAMPLES), start=1):
        col.html(show((HERE / "examples" / name).read_bytes()))
        col.button(f"Photo {i}", key=name, on_click=use_example, args=(name,), width="stretch")

# ----- right: the answer -----
with right.container(border=True):
    st.markdown("#### 2. The network's answer")
    if st.session_state.photo is None:
        st.info("Choose a photo. The answer appears here.")
    else:
        try:
            score = fake_score(get_model(), st.session_state.photo)
        except Exception:
            st.error("I could not read that file as a photo. Please try a JPG or PNG.")
        else:
            label, color = ("Fake", "#C4410C") if score > 0.5 else ("Real", "#06803A")
            a, b = st.columns([1, 1.3], vertical_alignment="center")
            a.html(show(st.session_state.photo))
            b.html(f"""<div class="ring" style="background:conic-gradient({color} {score:.1%}, #D9E4F1 0)">
                <div class="hole"><b>{score:.0%}</b>fake score</div></div>
                <div class="verdict" style="background:{color}">{label}</div>""")
            if st.session_state.truth:
                ok = st.session_state.truth == label
                st.html(f'<div class="note">True answer: {st.session_state.truth} '
                        f'({"the network is right" if ok else "the network is wrong"})</div>')
        st.button("Check another photo", type="primary", on_click=clear, width="stretch")

with st.expander("How it works and known limits"):
    st.markdown("""
- The network resizes the photo to 128×128 and gives a **fake score**. Above 50% it says Fake.
- 4 convolution blocks, 9.6 million parameters, trained from scratch in PyTorch on 30,000 images.
- Test accuracy: **93.1%** on 10,905 photos. It catches 93.9% of the fakes.
- Weak on blurred or very small photos: fakes can pass as real.
- Trained on one dataset of face photos. Other kinds of images give meaningless scores.
- Your photo is only used to compute the score. The app does not save it.
""")
st.caption("Student course project, not an official university service. Test photos: OpenForensics "
           "(Le et al., 2021), CC BY 4.0, https://zenodo.org/records/5528418")
