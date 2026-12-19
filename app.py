
"""DeepTrace AI: Streamlit interface and navigation. Run with: streamlit run app.py"""
import hashlib
import html
import logging
import uuid
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from gradcam import grad_cam, visualise
from model import load_model
from predict import face_crop, predict, read_image, to_tensor
from report_generator import build_report

LOGO = Path(__file__).parent / "assets" / "logo.png"
PAGES = {"Dashboard": "dashboard", "Image Analysis": "image_search", "Analysis History": "history",
         "About the Model": "neurology", "About the Project": "info"}
st.set_page_config(page_title="DeepTrace AI", page_icon=Image.open(LOGO), layout="wide")
ss = st.session_state
for key, value in {"dark": False, "history": [], "current": None, "upload_key": 0, "nav": "Dashboard"}.items():
    ss.setdefault(key, value)

# ---------- theme ----------
C = (dict(bg="#0B1420", panel="#121E2D", ink="#E8EEF5", soft="#9FB0C3", line="#243449", accent="#38BDF8",
          on="#06121F", real="#4ADE9A", fake="#FF7A85") if ss.dark else
     dict(bg="#F4F6F8", panel="#FFFFFF", ink="#1E2733", soft="#586577", line="#D8DEE6", accent="#144B86",
          on="#FFFFFF", real="#17714F", fake="#B02A3B"))
variables = "".join(f"--{k}:{v};" for k, v in C.items())
st.markdown("<style>@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');"
            f":root{{{variables}}}" """
.stApp,[data-testid="stHeader"]{background:var(--bg);color:var(--ink)}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp li,.stApp label,.stApp button,.stApp td,.stApp th{font-family:'IBM Plex Sans','Segoe UI',sans-serif}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp li,.stApp label,[data-testid="stCaptionContainer"]{color:var(--ink)}
.stApp h1{font-size:2.3rem;font-weight:600;letter-spacing:-.02em}

/* Improved typography */
.stApp p,
.stApp li,
.stApp label,
.stApp td,
.stApp th {
    font-size: 16px !important;
    line-height: 1.6 !important;
}

.stApp h1 {
    font-size: 2.6rem !important;
}

.stApp h2 {
    font-size: 2rem !important;
}

.stApp h3 {
    font-size: 1.5rem !important;
}

.stApp [data-testid="stCaptionContainer"] {
    font-size: 14px !important;
}

.stButton button,
.stDownloadButton button {
    font-size: 16px !important;
    padding: 0.55rem 1rem !important;
}

.brand {
    font-size: 1.3rem !important;
}

.panel {
    font-size: 16px;
    line-height: 1.7;
}

.verdict b {
    font-size: 2.8rem !important;
}

[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--line)}


/* Larger sidebar navigation */
[data-testid="stSidebar"] [role="radiogroup"] label {
    width: 100%;
    padding: 0.85rem 0.9rem !important;
    min-height: 52px;
    border-radius: 8px;
    margin-bottom: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 17px !important;
    font-weight: 500;
    line-height: 1.5;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:var(--bg);box-shadow:inset 3px 0 var(--accent)}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
.stButton button,.stDownloadButton button{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:6px}
.stButton button:hover,.stDownloadButton button:hover{border-color:var(--accent);color:var(--accent)}
button[kind="primary"],[data-testid="stBaseButton-primary"]{background:var(--accent)!important;border-color:var(--accent)!important}
button[kind="primary"] *,[data-testid="stBaseButton-primary"] *{color:var(--on)!important}
button p{color:inherit!important}
[data-testid="stFileUploaderDropzone"]{background:var(--panel);border:1.5px dashed var(--accent);padding:2rem;border-radius:8px}
[data-testid="stFileUploader"] *{color:var(--ink)}
[data-testid="stFileUploaderDropzone"] button{background:var(--bg);border:1px solid var(--line)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:1.2rem 1.4rem;margin-bottom:1rem;box-shadow:0 1px 3px #0000000f}
.verdict{border-left:6px solid var(--v)}.verdict b{font-size:2.6rem;color:var(--v);display:block;line-height:1.2}
table.t{width:100%;border-collapse:collapse;background:var(--panel)}
table.t td,table.t th{border:1px solid var(--line);padding:.55rem .8rem;text-align:left;color:var(--ink)}
.brand{font-weight:600;font-size:1.15rem}
[data-testid="stImage"] img{border:1px solid var(--line);border-radius:4px}
</style>""", unsafe_allow_html=True)


def panel(body, cls="", style=""):
    st.markdown(f'<div class="panel {cls}" style="{style}">{body}</div>', unsafe_allow_html=True)


def table(rows, header=None):
    head = "<tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>" if header else ""
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    st.markdown(f'<table class="t">{head}{body}</table>', unsafe_allow_html=True)


def go_to(page):
    ss.nav = page


def toggle_theme():
    ss.dark = not ss.dark


def reset():
    ss.current = None
    ss.upload_key += 1


@st.cache_resource(show_spinner="Loading the trained model…")
def get_model():
    return load_model()


def analyse(data, name, image, props):
    model, config, device = get_model()
    crop, found = face_crop(image, config["img_size"])
    tensor = to_tensor(crop, config, device)
    result = predict(model, tensor)
    heat = overlay = error = None
    try:
        heat, overlay = visualise(crop, grad_cam(model, tensor, result["label"]))
    except Exception as exc:
        logging.exception("Grad-CAM failed")
        error = str(exc)
    preview = image.copy()
    preview.thumbnail((1400, 1400))
    now = datetime.now().astimezone()
    props["Model input"] = f"{config['img_size']} × {config['img_size']} × 3"
    return dict(result, id=f"DT-{now:%Y%m%d}-{uuid.uuid4().hex[:8].upper()}", time=f"{now:%d %b %Y, %H:%M:%S %Z}",
                name=name, digest=hashlib.sha256(data).hexdigest(), props=props, original=preview, crop=crop,
                heat=heat, overlay=overlay, cam_error=error, face=found, device=device.type.upper(), pdf=None)


def show_result(r):
    colour = C["fake"] if r["label"] == "FAKE" else C["real"]
    left, right = st.columns([2, 3])
    with left:
        panel(f"Model prediction<b>{r['label']}</b>Analysis complete · EfficientNet-B0 on {r['device']}",
              "verdict", f"--v:{colour}")
        if not r["face"]:
            st.warning("No face was detected, so a centre crop was analysed. The model was trained only on faces; "
                       "do not rely on this result.")
        elif .35 < r["fake"] < .65:
            st.info("Borderline score: the model does not clearly separate the two classes for this image.")
    with right:
        values = [r["real"] * 100, r["fake"] * 100]
        fig = go.Figure(go.Bar(x=values, y=["REAL", "FAKE"], orientation="h", marker_color=[C["real"], C["fake"]],
                               text=[f"{v:.2f}%" for v in values], textposition="outside", cliponaxis=False)) 
    

        fig.update_layout(height=190, margin=dict(l=0, r=45, t=10, b=10), paper_bgcolor=C["panel"],
                          plot_bgcolor=C["panel"], font=dict(color=C["ink"]),
                          xaxis=dict(range=[0, 112], showgrid=False, visible=False), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key="chart_" + r["id"])
        st.caption("Confidence is the model's output score, not a guaranteed probability of authenticity.")
    st.subheader("Visual explanation")
    if r["heat"] is None:
        st.warning(f"Grad-CAM is unavailable: {r['cam_error']}")
    else:
        for col, key, title in zip(st.columns(3), ("crop", "heat", "overlay"),
                                   ("Original (region analysed)", "Grad-CAM heatmap", "Overlay")):
            col.markdown(f"**{title}**")
            col.image(r[key], width="stretch")
        st.caption("The highlighted regions represent areas that contributed to the model's prediction. This "
                   "visualization provides insight into the model's decision-making process but does not "
                   "independently prove image manipulation. Red is strongest, blue weakest.")
    st.subheader("Image properties")
    table([("Filename", r["name"]), *r["props"].items()])
    st.caption("File properties describe the upload; they cannot show whether an image is real or fake.")
    try:
        if r["pdf"] is None:
            r["pdf"] = build_report(r)
        st.download_button("Download Analysis Report (PDF)", r["pdf"], f"{r['id']}.pdf", "application/pdf",
                           type="primary", icon=":material/download:")
    except Exception:
        logging.exception("PDF generation failed")
        st.error("The PDF report could not be generated. Check the terminal for details.")


# ---------- navigation ----------

   
with st.sidebar:
    logo_col, title_col = st.columns([1, 3], vertical_alignment="center")

    with logo_col:
        st.image(str(LOGO), width=58)
    with title_col:
        st.markdown(
            f'<div style="font-size:25px; font-weight:800; '
            f'letter-spacing:-0.8px; white-space:nowrap; '
            f'color:{C["ink"]};">'
            'DeepTrace AI</div>',
            unsafe_allow_html=True
        ) 



    st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed",
             format_func=lambda p: f":material/{PAGES[p]}: {p}")

    
bar, toggle = st.columns([8, 1.4])
bar.caption("Image forensics workspace")
toggle.button("Light" if ss.dark else "Dark", on_click=toggle_theme, width="stretch",
              icon=":material/light_mode:" if ss.dark else ":material/dark_mode:")

# ---------- pages ----------
page = ss.nav
if page == "Dashboard":
    st.title("DeepTrace AI")
    st.subheader("AI-Powered Image Authenticity Analysis")
    st.write("Check a face image for signs of deepfake manipulation and see which regions influenced the model.")
    st.button("Start Analysis", type="primary", on_click=go_to, args=("Image Analysis",),
              icon=":material/image_search:")
    st.subheader("How an image is examined")
    for col, (title, text) in zip(st.columns(4), [
            ("1. Upload", "Add one JPG or PNG containing a face."),
            ("2. Prepare", "The largest face is cropped and normalised as in training."),
            ("3. Classify", "EfficientNet-B0 scores the face as REAL or FAKE."),
            ("4. Explain", "Grad-CAM maps influential regions and a PDF report is prepared.")]):
        with col:
            panel(f"<strong>{title}</strong><br>{text}", style="min-height:9rem")
    table([("Model", "EfficientNet-B0 (PyTorch)"), ("Input", "224 × 224 RGB face crop"),
           ("Training data", "FaceForensics++ C23"), ("Test accuracy", "78.4% on 1,152 held-out face images")])

elif page == "Image Analysis":
    st.title("Image Analysis")
    upload = st.file_uploader("Drop one face image here (JPG, JPEG or PNG, up to 10 MB)",
                              type=["jpg", "jpeg", "png"], key=f"up{ss.upload_key}")
    if upload:
        data = upload.getvalue()
        try:
            image, props = read_image(data)
        except ValueError as exc:
            st.error(str(exc))
        else:
            if ss.current and ss.current["digest"] != hashlib.sha256(data).hexdigest():
                ss.current = None
            col, info = st.columns([1, 2])
            col.image(image, width="stretch")
            with info:
                table([("Filename", upload.name), ("Dimensions", props["Dimensions"])])
                st.write("")
                if st.button("Analyse Image", type="primary", icon=":material/search:"):
                    try:
                        with st.spinner("Analysing image…"):
                            ss.current = analyse(data, upload.name, image, props)
                            ss.history = [ss.current, *ss.history][:20]
                    except (FileNotFoundError, ValueError, RuntimeError) as exc:
                        logging.exception("Analysis failed")
                        st.error(str(exc))
                    except Exception:
                        logging.exception("Analysis failed")
                        st.error("Analysis failed. Check the terminal for details.")
    if upload or ss.current:
        st.button("Clear", on_click=reset, icon=":material/refresh:")
    if ss.current:
        if not upload:
            st.info(f"Showing the selected result for {ss.current['name']}.")
        show_result(ss.current)

elif page == "Analysis History":
    st.title("Analysis History")
    st.caption("Kept only for this browser session (latest 20). Refreshing the page or stopping the app erases it.")
    if not ss.history:
        st.info("No analyses yet. Open Image Analysis to examine your first image.")
    else:
        table([(r["name"], r["label"], f"{r['real']:.2%}", f"{r['fake']:.2%}", r["time"]) for r in ss.history],
              ["Filename", "Prediction", "REAL", "FAKE", "Analysed"])
        st.write("")

        def open_result(record):
            reset()
            ss.current = record
            go_to("Image Analysis")

        for r in ss.history:
            st.button(f"View {r['name']} ({r['id']})", key=r["id"], on_click=open_result, args=(r,))

elif page == "About the Model":
    st.title("About the Model")
    table([("Architecture", "EfficientNet-B0, ImageNet transfer learning"), ("Framework", "PyTorch / torchvision"),
           ("Task", "Binary classification: REAL = 0, FAKE = 1"), ("Output", "One logit, converted with sigmoid"),
           ("Head", "Dropout 0.5 + Linear (1280 → 1)"), ("Checkpoint", "Epoch 18, chosen by validation AUC"),
           ("Explainability", "Grad-CAM on the final convolutional block")])
    st.subheader("Evaluation from the training notebook")
    table([("Accuracy", "77.4%", "78.4%"), ("Precision (FAKE)", "82.3%", "78.9%"), ("Recall (FAKE)", "69.8%", "77.4%"),
           ("Recall (REAL)", "85.0%", "79.3%"), ("F1-score (FAKE)", "0.756", "0.782"), ("ROC-AUC", "0.873", "0.852")],
          ["Metric", "Validation", "Test"])
    st.subheader("Test recall by manipulation method")
    table([("Deepfakes", "88.5%"), ("FaceSwap", "84.3%"), ("FaceShifter", "83.2%"), ("Face2Face", "68.4%"),
           ("NeuralTextures", "63.6%")], ["Method", "Fakes detected"])

else:
    st.title("About the Project")
    for title, text in [
        ("Problem", "Manipulated face imagery is increasingly convincing and hard to judge by eye."),
        ("Motivation", "Reviewers need a quick second opinion that also shows what influenced it."),
        ("Objective", "Classify a face image as REAL or FAKE and explain the prediction."),
        ("Approach", "Face detection, a fine-tuned EfficientNet-B0 classifier and Grad-CAM."),
        ("Technologies", "Python, Streamlit, PyTorch, OpenCV, Pillow, Plotly and ReportLab."),
        ("Application", "Academic demonstration and AI-assisted screening of face images."),
        ("Limitations", "Trained on FaceForensics++ video frames. It may fail on other generators, fully synthetic "
                        "faces, heavy compression or edits, and images without a clear frontal face. It errs in roughly "
                        "one of five test cases and is not forensic evidence.")]:
        panel(f"<strong>{title}</strong><br>{text}")
