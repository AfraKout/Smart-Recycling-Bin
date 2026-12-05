"""Interface française. Lancer avec streamlit run app/streamlit_app.py."""

import base64
import hashlib
import io
import sys
from collections import Counter
from dataclasses import asdict
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cascade import CascadeConfig, analyze_cascade, analyze_classic  # noqa: E402
from app.fusion import BIN_COLORS  # noqa: E402
from app.inference import BOTTLE, MATERIAL, RECYCLE, encode_image  # noqa: E402

HIERARCHICAL = "Analyse hiérarchique"
CLASSIC = "Analyse classique"
MODES = {"Stricte": "strict", "Secours si aucun objet": "on_empty", "Assistée": "assisted"}
NAMES = {
    RECYCLE: "Recyclage", "recheck": "Recyclage sur le recadrage",
    MATERIAL: "Matériau", BOTTLE: "Contenant",
}
LABELS = {
    "metal": "Métal",
    "canette_alu": "Canette en aluminium",
    "bouteille_pet": "Bouteille PET",
    "bouteille_verre": "Bouteille en verre",
    "bouteille_lait_hdpe": "Bouteille de lait en PEHD",
}
STATUS = {
    "accepted": "Retenu", "skipped": "Non nécessaire", "missing": "Sans résultat",
    "unavailable": "Indisponible", "blocked": "Bloqué", "mock": "Fictif", "low": "Score faible",
    "provisional": "Provisoire",
    "conflict": "Désaccord", "confirmed": "Décision de la cascade",
    "fallback": "Repli", "uncertain": "Incertain", "classic": "Fusion classique",
    "demo": "Démonstration",
}
REJECTION_REASONS = {
    "center_outside_target": "Centre hors de l’objet",
    "target_iou_below_threshold": "Recouvrement insuffisant",
    "closer_or_ambiguous_neighbor": "Objet voisin plus proche ou ambigu",
    "score_below_threshold": "Score sous le seuil",
    "lower_rank": "Autre boîte mieux appariée",
    "material_conflict": "Sous-type incompatible avec le matériau",
}
NEUTRAL = "#737d78"

STYLE = """
<style>
    .block-container { max-width: 100rem; padding: 1.15rem max(1rem, 2.5vw) 3rem; }
    [data-testid="stAppViewContainer"] h1 { letter-spacing: -.04em; }
    [data-testid="stAppDeployButton"] { display: none; }
    [data-testid="stBaseButton-primary"] {
        background: #24664e; border-color: #24664e; color: white;
    }
    [data-testid="stBaseButton-primary"]:hover:not(:disabled) { background: #1b523e; }
    [data-testid="stBaseButton-primary"]:disabled { opacity: .55; }
    [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
        background-color: #24664e; border-color: #24664e;
    }
    [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {
        font-size: 0;
    }
    [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {
        content: "Choisir un fichier"; font-size: .875rem;
    }
    .summary { display: flex; flex-wrap: wrap; gap: 1rem 1.75rem; align-items: center; }
    .summary dl { margin: 0; display: grid; grid-template-columns: repeat(4, auto);
        gap: .65rem 1.5rem; }
    .summary dt, .summary-bins { font-size: .875rem; }
    .summary dd { margin: .05rem 0 0; font-size: 1.45rem; font-weight: 650; }
    .bins { display: flex; flex-wrap: wrap; gap: .45rem .65rem; margin-top: .35rem; }
    .bin-chip { display: inline-flex; gap: .4rem; align-items: center;
        border: 1px solid #80958755; border-radius: .45rem; padding: .28rem .55rem; }
    .bin-dot { width: .65rem; height: .65rem; border-radius: 50%; }
    .path { display: flex; flex-wrap: wrap; align-items: center; gap: .35rem;
        margin: .65rem 0 .85rem; font-size: .86rem; }
    .path span { padding: .25rem .55rem; border: 1px solid #80958766;
        border-radius: .45rem; font-weight: 600; }
    .path .accepted, .path .decision { background: #628c6026; }
    .path .skipped { border-style: dashed; }
    .path .low, .path .conflict, .path .unavailable, .path .blocked, .path .provisional {
        background: #ad742122;
    }
    .object-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 9rem), 1fr));
        gap: .65rem; }
    .object-card { min-width: 0; margin: 0; padding: .4rem; border: 1px solid #80958755;
        border-radius: .5rem; }
    .object-card.selected { border-color: #56816a; box-shadow: inset 0 0 0 1px #56816a; }
    .object-card img { display: block; height: 5.25rem; width: 100%; object-fit: contain;
        background: #80958713; border-radius: .3rem; }
    .object-card figcaption { padding: .38rem .1rem .1rem; font-size: .82rem; }
    .object-class { display: block; font-size: .9rem; overflow-wrap: anywhere; }
    .object-meta { display: flex; flex-direction: column; gap: .24rem; padding-top: .25rem; }
    .object-assignment { display: flex; gap: .35rem; align-items: center; font-weight: 600; }
    .object-card.fallback .object-meta { border-inline-start: 3px solid #ad7421; padding-inline-start: .32rem; }
    .object-card.uncertain .object-meta { border-inline-start: 3px dashed #737d78; padding-inline-start: .32rem; }
    .decision { background: #628c6026; border-radius: .45rem; }
    @media (max-width: 640px) {
        .summary dl { grid-template-columns: repeat(2, minmax(0, 1fr)); width: 100%; }
    }
</style>
"""


def label_name(label):
    return LABELS.get(label, label.capitalize() if label else "Indéterminé")


def bin_name(bin_id):
    return bin_id.capitalize() if bin_id else "Sans bac"


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def draw(image, objects):
    preview = image.copy()
    preview.thumbnail((1300, 930))
    draw = ImageDraw.Draw(preview)
    sx, sy = preview.width / image.width, preview.height / image.height
    width = max(1, round(preview.width / 650))
    try:
        font = ImageFont.load_default(size=max(12, min(22, round(preview.width / 55))))
    except TypeError:
        font = ImageFont.load_default()
    tags = []
    for obj in objects:
        x1, y1, x2, y2 = obj.box
        x1, x2 = round(x1 * sx), min(round(x2 * sx), preview.width - 1)
        y1, y2 = round(y1 * sy), min(round(y2 * sy), preview.height - 1)
        x1, y1 = min(x1, x2), min(y1, y2)
        color = BIN_COLORS.get(obj.bin, NEUTRAL)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        tags.append((x1, y1, x2, y2, str(obj.id), color))
    occupied = []
    for x1, y1, x2, y2, text, color in tags:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tag_width, tag_height = right - left + 8, bottom - top + 6
        for x, y in ((x1, y1), (x2 - tag_width, y1), (x1, y2 - tag_height),
                     (x2 - tag_width, y2 - tag_height)):
            x = max(0, min(x, preview.width - tag_width))
            y = max(0, min(y, preview.height - tag_height))
            tag = (x, y, x + tag_width, y + tag_height)
            if all(tag[0] >= b[2] or tag[2] <= b[0] or tag[1] >= b[3] or tag[3] <= b[1]
                   for b in occupied):
                break
        occupied.append(tag)
        draw.rounded_rectangle(tag, radius=3, fill="#fafbf7", outline=color, width=1)
        draw.text((x + 4 - left, y + 3 - top), text, fill="#172823", font=font)
    return preview


def summarize(analysis):
    with st.container(border=True):
        metrics = [
            ("Objets", len(analysis.objects)),
            ("Appels aux services", len(analysis.calls)),
            ("Durée", f"{number(analysis.elapsed_ms / 1000)} s"),
            ("Décisions de repli", sum(obj.status == "fallback" for obj in analysis.objects)),
        ]
        items = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in metrics)
        counts = Counter(obj.bin for obj in analysis.objects)
        chips = [
            f'<span class="bin-chip"><span class="bin-dot" style="background:{color}"></span>'
            f'{bin_name(bin_id)} <strong>{counts[bin_id]}</strong></span>'
            for bin_id, color in {**BIN_COLORS, None: NEUTRAL}.items()
        ]
        st.markdown(
            f'<div class="summary"><dl>{items}</dl><div class="summary-bins">'
            f'<strong>Répartition par bac</strong><div class="bins">{"".join(chips)}</div></div></div>',
            unsafe_allow_html=True,
        )


def raw_calls(calls):
    return [{"service": call.service, "statut": STATUS.get(call.status, "Réel"),
             "réponse": call.response, "erreur": call.error} for call in calls]


def object_details(obj, hierarchical):
    stages = obj.stages
    if hierarchical:
        steps = [f'<span class="{stages[name].status}">{NAMES[name]}</span>'
                 for name in (RECYCLE, MATERIAL, BOTTLE)]
        steps.append('<span class="decision">Décision</span>')
        st.markdown('<div class="path">' + ' → '.join(steps) + '</div>', unsafe_allow_html=True)
    rows = []
    for name in (RECYCLE, "recheck", MATERIAL, BOTTLE):
        if name in stages:
            stage = stages[name]
            prediction = stage.prediction
            rows.append({
                "Étape": NAMES[name],
                "Prédiction": label_name(prediction.label) if prediction else "—",
                "Score": number(prediction.score, 3) if prediction else "—",
                "Statut": STATUS[stage.status],
                "Explication": stage.reason,
            })
    st.table(rows)
    st.write(obj.reason)
    if obj.provenance:
        st.write("**Provenance de la boîte sur la photo**")
        st.json({name: asdict(pred) for name, pred in obj.provenance.items()}, expanded=False)
    removed = []
    for name, stage in stages.items():
        for item in getattr(stage, "rejections", ()):
            detail = asdict(item)
            detail["reason"] = REJECTION_REASONS.get(item.reason, item.reason)
            removed.append({"étape": NAMES[name], **detail})
    if removed:
        st.write("**Prédictions écartées**")
        st.json(removed, expanded=False)
    crops = [stage.call for stage in stages.values() if stage.call is not None]
    if crops:
        st.write("**Prédictions brutes du recadrage**")
        st.json(raw_calls(crops), expanded=False)


def render_gallery(image, objects, selected):
    figures = []
    for obj in objects:
        crop = image.crop(obj.crop_box)
        crop.thumbnail((270, 160))
        uri = base64.b64encode(encode_image(crop)).decode("ascii")
        description = escape(f"{obj.id} · {label_name(obj.label)}")
        selected_class = " selected" if obj.id == selected else ""
        score = getattr(obj, "score", None)
        score_text = number(score, 3) if score is not None else "—"
        assignment = f"Bac {obj.bin}" if obj.bin else "Bac indéterminé"
        color = BIN_COLORS.get(obj.bin, NEUTRAL)
        figures.append(
            f'<figure class="object-card {obj.status}{selected_class}"><img src="data:image/jpeg;base64,{uri}" alt="">'
            f'<figcaption><strong class="object-class">{description}</strong><div class="object-meta">'
            f'<span>Score du modèle {score_text}</span><span class="object-assignment">'
            f'<span class="bin-dot" style="background:{color}"></span>{assignment}</span>'
            f'<span>{STATUS[obj.status]}</span></div></figcaption></figure>'
        )
    st.markdown(
        '<div class="object-grid" role="region" aria-label="Recadrages détectés">'
        + "".join(figures) + "</div>", unsafe_allow_html=True,
    )


def render_results(image, analysis, hierarchical, identity):
    st.subheader("Résultats")
    if analysis.demo:
        st.warning("Démonstration avec réponses fictives. Les bacs affichés sont des exemples.")
    problems = Counter((call.service, call.status) for call in analysis.calls if call.status != "real")
    if problems and not analysis.demo:
        messages = [f"{NAMES[service]} · {STATUS[status]} ({count})"
                    for (service, status), count in problems.items()]
        st.warning("Appels écartés ou indisponibles — " + " / ".join(messages))
        errors = {}
        for call in analysis.calls:
            if call.error:
                errors.setdefault(call.service, call.error)
        if errors:
            with st.expander("Erreurs des services"):
                for service, error in errors.items():
                    st.text(f"{service} — {error}")
    summarize(analysis)
    photo, gallery = st.columns([6, 5], gap="medium")
    objects = analysis.objects
    with gallery:
        with st.container(border=True):
            st.subheader("Objets détectés", anchor=False)
            selected = None
            if objects:
                choices = {obj.id: obj for obj in objects}

                def object_option(value):
                    return (f"{value} · {label_name(choices[value].label)}"
                            if value is not None else "Tous les objets")

                selected = st.selectbox("Objet à inspecter", [*choices, None], format_func=object_option,
                                        key=f"focus_{identity}")
                visible_objects = [choices[selected]] if selected is not None else objects
                render_gallery(image, objects, selected)
                for obj in visible_objects:
                    with st.expander(f"Détails techniques · objet {object_option(obj.id)}"):
                        object_details(obj, hierarchical)
            else:
                st.info("Aucun objet détecté dans cette analyse.")
    with photo:
        with st.container(border=True):
            st.subheader("Photo annotée", anchor=False)
            isolate = selected is not None and st.checkbox("Isoler l’objet sur la photo")
            visible = [obj for obj in objects if obj.id == selected] if isolate else objects
            st.image(draw(image, visible), use_container_width=True)
            with st.expander("Prédictions brutes de la photo"):
                st.json(raw_calls(analysis.image_calls))


def main():
    st.set_page_config(page_title="Smart Recycling Bin", page_icon="♻️", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Smart Recycling Bin")
    st.caption("Identifiez les déchets sur une photo et trouvez le bac adapté.")
    with st.container(border=True):
        mode_col, local_col, source_col = st.columns([5, 6, 3])
        mode = mode_col.radio("Analyse", [HIERARCHICAL, CLASSIC], horizontal=True)
        hierarchical = mode == HIERARCHICAL
        localization = "strict"
        if hierarchical:
            choice = local_col.radio("Localisation", list(MODES), horizontal=True)
            localization = MODES[choice]
        source = source_col.radio("Source", ["Fichier", "Caméra"], horizontal=True)
        upload_col, action_col = st.columns([5, 1])
        uploaded = (upload_col.file_uploader("Fichier à analyser", type=["jpg", "jpeg", "png"])
                    if source == "Fichier" else upload_col.camera_input("Prendre une photo"))
        run = action_col.button("Lancer l’analyse", type="primary", disabled=uploaded is None)
    if uploaded is None:
        return
    payload = uploaded.getvalue()
    fingerprint = hashlib.sha256(payload).hexdigest()
    if st.session_state.get("photo_fingerprint") != fingerprint:
        st.session_state["photo_fingerprint"] = fingerprint
        st.session_state["analyses"] = {}
    cache = st.session_state["analyses"]
    mode_key = (mode, localization)
    if run:
        try:
            with Image.open(io.BytesIO(payload)) as source_image:
                image = source_image.convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            st.error("Impossible de lire cette image.")
            return
        with st.spinner("Analyse de la photo…"):
            if hierarchical:
                try:
                    config = CascadeConfig.load()
                except (OSError, ValueError, TypeError) as error:
                    st.error(f"Configuration de la cascade invalide. {error}")
                    return
                analysis = analyze_cascade(image, localization=localization, config=config)
            else:
                analysis = analyze_classic(image)
        cache[mode_key] = (image, analysis)
    if mode_key in cache:
        image, analysis = cache[mode_key]
        st.caption(mode + (f" · {choice}" if hierarchical else ""))
        render_results(image, analysis, hierarchical, (fingerprint, *mode_key))


if __name__ == "__main__":
    main()
