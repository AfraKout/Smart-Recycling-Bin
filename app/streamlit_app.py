"""Page web Smart Recycling Bin (partie de Khaled).

Lancer :  streamlit run app/streamlit_app.py   (port 8501)

1. L'utilisateur envoie une photo.
2. La page l'envoie aux 3 services EN PARALLÈLE.
3. Les boîtes sont fusionnées (fusion.py) et chaque déchet reçoit son bac.
4. Si un service est en panne, la page continue avec les autres et affiche un avertissement.
"""
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion import BIN_COLORS, fuse  # noqa: E402

SERVICES = {
    "material-service": os.environ.get("MATERIAL_URL", "http://localhost:8001"),
    "recycle-service": os.environ.get("RECYCLE_URL", "http://localhost:8002"),
    "bottle-service": os.environ.get("BOTTLE_URL", "http://localhost:8003"),
}
TIMEOUT_S = 30


def call_service(name, url, image_bytes):
    """Renvoie (name, réponse JSON ou None, message d'erreur ou None)."""
    try:
        r = requests.post(
            f"{url}/predict",
            files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
            timeout=TIMEOUT_S,
        )
        r.raise_for_status()
        return name, r.json(), None
    except requests.RequestException as e:
        return name, None, str(e)


def call_all(image_bytes):
    with ThreadPoolExecutor(max_workers=len(SERVICES)) as pool:
        futures = [pool.submit(call_service, n, u, image_bytes) for n, u in SERVICES.items()]
        return [f.result() for f in futures]


def draw(image, objects):
    image = image.copy()
    d = ImageDraw.Draw(image)
    width = max(2, image.width // 200)
    try:
        font = ImageFont.load_default(size=max(14, image.width // 45))
    except TypeError:  # vieux Pillow
        font = ImageFont.load_default()
    for i, obj in enumerate(objects, 1):
        color = BIN_COLORS[obj["bin"]]
        x1, y1, x2, y2 = obj["box"]
        d.rectangle([x1, y1, x2, y2], outline=color, width=width)
        text = f"{i}. {obj['label']} {obj['score']:.2f} -> bac {obj['bin']}"
        tb = d.textbbox((x1, y1), text, font=font)
        d.rectangle([tb[0], tb[1] - 2, tb[2] + 4, tb[3] + 2], fill=color)
        d.text((x1 + 2, y1), text, fill="white", font=font)
    return image


st.set_page_config(page_title="Smart Recycling Bin", page_icon="♻️", layout="wide")
st.title("♻️ Smart Recycling Bin")
st.caption("Chaque déchet détecté reçoit sa boîte, sa classe et son bac : jaune, vert ou marron.")

with st.sidebar:
    st.header("État des services")
    for name, url in SERVICES.items():
        try:
            h = requests.get(f"{url}/health", timeout=2).json()
            st.success(f"{name} : {h['mode']}")
        except requests.RequestException:
            st.error(f"{name} : injoignable ({url})")

source = st.radio("Image", ["Envoyer un fichier", "Caméra"], horizontal=True)
uploaded = (
    st.file_uploader("Photo de déchets", type=["jpg", "jpeg", "png"])
    if source == "Envoyer un fichier"
    else st.camera_input("Prendre une photo")
)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)

    with st.spinner("Analyse par les 3 détecteurs..."):
        results = call_all(buf.getvalue())

    responses = []
    for name, resp, err in results:
        if resp is None:
            st.warning(f"⚠️ {name} ne répond pas : on continue avec les autres.")
            print(f"[{name}] erreur : {err}")
        else:
            responses.append(resp)

    objects = fuse(responses)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.image(draw(image, objects), use_container_width=True)
    with col2:
        st.subheader(f"{len(objects)} déchet(s) détecté(s)")
        for i, obj in enumerate(objects, 1):
            st.markdown(
                f"**{i}. {obj['label']}** ({obj['score']:.2f}) → bac **{obj['bin']}**  \n"
                f"<small>décidé par {obj['decided_by']}</small>",
                unsafe_allow_html=True,
            )
        with st.expander("Réponses brutes des services"):
            st.json(responses)
        with st.expander("Détail de la fusion"):
            st.json(objects)
