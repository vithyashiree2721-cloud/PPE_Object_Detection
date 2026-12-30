import io
import os
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from ultralytics import YOLO

st.set_page_config(page_title="Construction PPE Safety Detector", layout="wide")

WEIGHTS = Path(__file__).parent / "best.pt"
VIOLATIONS = ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]
IMAGE_TYPES = ["jpg", "jpeg", "png"]
VIDEO_TYPES = ["mp4", "avi", "mov"]
FRAME_STEP = 3  # process every 3rd video frame to stay responsive on a CPU


@st.cache_resource
def load_model():
    return YOLO(str(WEIGHTS))


def detect(source, conf, iou):
    """Run the model. source is a PIL image (RGB) or an OpenCV frame (BGR).

    Ultralytics expects NumPy arrays in BGR order, so an uploaded photo must be passed
    as a PIL image, not as np.array(image), or the model sees red and blue swapped.
    """
    return model.predict(source=source, conf=conf, iou=iou, imgsz=640, verbose=False)[0]


def count_classes(result):
    counts = {}
    for class_id in result.boxes.cls.int().tolist():
        name = result.names[class_id]
        counts[name] = counts.get(name, 0) + 1
    return counts


def show_speed(result):
    """Object count, model time for this image, and the speed that time corresponds to."""
    ms = sum(result.speed.values())  # preprocessing + inference + postprocessing
    a, b, c = st.columns(3)
    a.metric("Objects detected", len(result.boxes))
    b.metric("Detection time", f"{ms:.0f} ms")
    c.metric("Equivalent speed", f"{1000 / ms:.1f} FPS")


def show_summary(counts):
    violations = {k: v for k, v in counts.items() if k in VIOLATIONS}
    if violations:
        st.error("Possible PPE violation: " + ", ".join(f"{k} x{v}" for k, v in violations.items()))
    elif counts:
        st.success("No PPE violations detected by the model at this confidence threshold.")
    if counts:
        st.subheader("Detection summary")
        st.bar_chart(pd.Series(counts, name="Count").sort_values(ascending=False))
    else:
        st.info("No objects detected above the selected confidence threshold.")


def detections_table(result):
    rows = []
    for box, score, class_id in zip(
        result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.int().tolist()
    ):
        rows.append([result.names[class_id], round(score, 3), *(round(v) for v in box)])
    return pd.DataFrame(rows, columns=["Class", "Confidence", "X min", "Y min", "X max", "Y max"])


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def pdf_report(filename, image, annotated, table, conf, iou, ms):
    styles = getSampleStyleSheet()
    violations = table[table["Class"].isin(VIOLATIONS)]["Class"].value_counts()
    finding = ", ".join(f"{k} x{v}" for k, v in violations.items()) or "none detected by the model"
    story = [
        Paragraph("PPE detection report", styles["Title"]),
        Paragraph(f"Image: {escape(filename)}", styles["Normal"]),
        Paragraph(f"Confidence threshold {conf:.2f}, IoU threshold {iou:.2f}", styles["Normal"]),
        Paragraph(f"Objects detected: {len(table)}", styles["Normal"]),
        Paragraph(f"Detection time: {ms:.0f} ms", styles["Normal"]),
        Paragraph(f"Possible violations: {escape(finding)}", styles["Normal"]),
    ]
    for title, picture in [("Original", image), ("Detections", annotated)]:
        scale = min(450 / picture.width, 230 / picture.height)
        story += [
            Paragraph(title, styles["Heading2"]),
            PdfImage(io.BytesIO(png_bytes(picture)), picture.width * scale, picture.height * scale),
        ]
    if not table.empty:
        rows = [list(table.columns)] + table.astype(str).values.tolist()
        grid = Table(rows, repeatRows=1)
        grid.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ]))
        story += [Spacer(1, 12), grid]
    story += [Spacer(1, 12), Paragraph(
        "The model can miss objects. A missing detection does not prove that PPE is absent, and "
        "detected PPE does not prove that every worker is wearing it.", styles["Normal"])]
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4).build(story)
    return buffer.getvalue()


def process_image(uploaded, conf, iou):
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. It may be damaged. Try another JPG or PNG.")
        return
    result = detect(image, conf, iou)
    annotated = Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))  # plot() returns BGR
    left, right = st.columns(2)
    left.image(image, caption="Original")
    right.image(annotated, caption="Detections")
    show_speed(result)
    show_summary(count_classes(result))

    table = detections_table(result)
    if not table.empty:
        st.subheader("Individual detections")
        st.dataframe(table, hide_index=True)
    st.subheader("Download results")
    a, b, c = st.columns(3)
    a.download_button("Annotated image", png_bytes(annotated), "ppe_detection.png", "image/png")
    b.download_button("CSV table", table.to_csv(index=False), "ppe_detections.csv", "text/csv")
    c.download_button("PDF report", pdf_report(uploaded.name, image, annotated, table, conf, iou,
                      sum(result.speed.values())), "ppe_report.pdf", "application/pdf")


def process_video(uploaded, conf, iou):
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        path = tmp.name
    cap = cv2.VideoCapture(path)
    frame_box, status = st.empty(), st.empty()
    frame_no = processed = flagged = 0
    total_ms = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if (frame_no - 1) % FRAME_STEP:
                continue
            result = detect(frame, conf, iou)
            processed += 1
            ms = sum(result.speed.values())
            total_ms += ms
            violations = {k: v for k, v in count_classes(result).items() if k in VIOLATIONS}
            flagged += bool(violations)
            frame_box.image(result.plot(), caption=f"Frame {frame_no}", channels="BGR")
            status.write(f"Objects: {len(result.boxes)} | Detection time: {ms:.0f} ms | "
                         f"Possible violations in this frame: {violations or 'none'}")
    finally:
        cap.release()
        os.remove(path)
    if processed:
        average = total_ms / processed
        st.success(f"Finished: {processed} frames checked, {flagged} with a possible violation. "
                   f"Average detection time {average:.0f} ms per frame ({1000 / average:.1f} FPS).")
    else:
        st.error("This video could not be read. Try an MP4 (H.264) file.")


st.title("Construction Site PPE Compliance Dashboard")
st.write(
    "Upload a construction site image or short video, or take a photo with your camera. The model (YOLOv8s) detects workers, "
    "PPE (hardhat, mask, safety vest), missing PPE, cones, machinery and vehicles."
)
conf = st.sidebar.slider("Confidence threshold", 0.10, 0.90, 0.40, 0.05)
st.sidebar.caption("Lower = catches more violations but more false alarms.")
iou = st.sidebar.slider("IoU threshold (NMS)", 0.10, 0.90, 0.45, 0.05)
st.sidebar.caption("Lower = removes more overlapping boxes.")
st.sidebar.caption(
    "The model can miss violations, and it does not match each item of PPE to a specific "
    "worker. Use it to support a safety officer, not to replace one."
)
model = load_model()

source = st.radio("Input", ["Upload image or video", "Camera photo"], horizontal=True)
if source == "Camera photo":
    photo = st.camera_input("Take a photo")
    if photo is not None:
        process_image(photo, conf, iou)
else:
    uploaded = st.file_uploader("Upload image or video", type=IMAGE_TYPES + VIDEO_TYPES)
    if uploaded is not None:
        if uploaded.size == 0:
            st.error("This file is empty. Choose another file.")
        elif Path(uploaded.name).suffix.lower().lstrip(".") in IMAGE_TYPES:
            process_image(uploaded, conf, iou)
        elif st.button("Process video"):
            process_video(uploaded, conf, iou)
