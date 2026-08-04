# app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import os
from datetime import datetime
import time

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="AI Crack Detection Dashboard",
    page_icon="🧠",
    layout="wide"
)

# ==========================
# CREATE SAVE FOLDER
# ==========================

os.makedirs("saved_results", exist_ok=True)

# ==========================
# CUSTOM CSS
# ==========================

st.markdown("""
<style>

.stApp{
    background:#050816;
}

#MainMenu {
    visibility:hidden;
}

footer {
    visibility:hidden;
}

header {
    visibility:hidden;
}

.main-header{
    background:linear-gradient(135deg,#0f172a,#2563eb,#7c3aed);
    padding:20px;
    border-radius:20px;
    text-align:center;
    margin-bottom:20px;
    box-shadow:0px 0px 25px rgba(37,99,235,.5);
}

.main-header h1{
    color:white;
    margin:0;
    font-size:45px;
}

.main-header p{
    color:#dbeafe;
    font-size:18px;
}

.dashboard-card{
    background:#081120;
    border:2px solid #00bfff;
    border-radius:18px;
    padding:18px;
    text-align:center;
    box-shadow:0px 0px 15px #00bfff;
}

.dashboard-card h3{
    color:white;
}

.dashboard-card h2{
    color:#00bfff;
}

.pipeline-card{
    background:#0f172a;
    border:1px solid #2563eb;
    border-radius:12px;
    padding:12px;
    text-align:center;
    color:white;
}

.analysis-box{
    background:#081120;
    border:2px solid #00bfff;
    border-radius:15px;
    padding:20px;
    color:white;
    box-shadow:0px 0px 12px #00bfff;
}

[data-testid="stMetric"]{
    background:#081120;
    border:2px solid #00bfff;
    border-radius:15px;
    padding:10px;
    box-shadow:0px 0px 12px #00bfff;
}

[data-testid="stFileUploader"]{
    border:2px dashed #00bfff;
    border-radius:15px;
    padding:15px;
    background:#081120;
}

.footer{
    text-align:center;
    color:#94a3b8;
    margin-top:30px;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# HEADER
# ==========================

st.markdown("""
<div class="main-header">
<h1>🧠 AI Structural Crack Detection Dashboard</h1>
<p>OpenCV • Computer Vision • ORB • Contour Analysis</p>
</div>
""", unsafe_allow_html=True)

# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("⚙️ Detection Settings")

canny_low = st.sidebar.slider(
    "Canny Lower Threshold",
    0,
    255,
    100
)

canny_high = st.sidebar.slider(
    "Canny Upper Threshold",
    0,
    255,
    200
)

orb_features = st.sidebar.slider(
    "ORB Features",
    500,
    3000,
    1500
)

min_contour_area = st.sidebar.slider(
    "Minimum Crack Area",
    10,
    500,
    100
)

st.sidebar.markdown("---")

st.sidebar.success("🟢 System Ready")

# ==========================
# TOP CARDS
# ==========================

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class="dashboard-card">
    <h3>Technology</h3>
    <h2>OpenCV</h2>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="dashboard-card">
    <h3>Detector</h3>
    <h2>ORB + Contours</h2>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="dashboard-card">
    <h3>Mode</h3>
    <h2>Real-Time</h2>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class="dashboard-card">
    <h3>Status</h3>
    <h2>🟢 Active</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# FILE UPLOAD
# ==========================

st.markdown("## 📤 Upload Crack Inspection Image")

uploaded_file = st.file_uploader(
    "",
    type=["jpg", "jpeg", "png"]
)

# ==========================
# PROCESS IMAGE
# ==========================

if uploaded_file is not None:

    progress = st.progress(0)

    for i in range(100):
        time.sleep(0.01)
        progress.progress(i + 1)

    image = Image.open(uploaded_file).convert("RGB")

    image_np = np.array(image)

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    # Blur
    blur = cv2.blur(gray, (3,3))

    # Log Transform
    img_log = (
        np.log(blur + 1)
        /
        np.log(1 + np.max(blur))
    ) * 255

    img_log = np.array(
        img_log,
        dtype=np.uint8
    )

    # Bilateral Filter
    bilateral = cv2.bilateralFilter(
        img_log,
        5,
        75,
        75
    )

    # Edge Detection
    edges = cv2.Canny(
        bilateral,
        canny_low,
        canny_high
    )

    # Morphological Closing
    kernel = np.ones((5,5), np.uint8)

    closing = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Contour Detection
    contours, _ = cv2.findContours(
        closing,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_img = image_np.copy()

    crack_area = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > min_contour_area:

            crack_area += area

            cv2.drawContours(
                contour_img,
                [contour],
                -1,
                (255,0,0),
                2
            )

    # ORB Detection
    orb = cv2.ORB_create(
        nfeatures=orb_features
    )

    keypoints, descriptors = orb.detectAndCompute(
        closing,
        None
    )

    featured_img = cv2.drawKeypoints(
        contour_img,
        keypoints,
        None,
        color=(0,255,0)
    )

    # Overlay
    overlay = image_np.copy()
    overlay[edges > 0] = [255,0,0]

    # Metrics
    crack_score = len(keypoints)

    total_area = image_np.shape[0] * image_np.shape[1]

    crack_percentage = round(
        (crack_area / total_area) * 100,
        2
    )

    confidence = min(
        round((crack_score / 500) * 100, 2),
        99.5
    )

    # Severity
    if crack_percentage < 2:
        severity = "LOW"
        severity_color = "🟢"

    elif crack_percentage < 5:
        severity = "MEDIUM"
        severity_color = "🟡"

    else:
        severity = "HIGH"
        severity_color = "🔴"

    st.success("✅ Crack Analysis Completed Successfully")

    # ==========================
    # PIPELINE
    # ==========================

    st.markdown("## ⚙️ Processing Pipeline")

    p1,p2,p3,p4,p5 = st.columns(5)

    with p1:
        st.markdown('<div class="pipeline-card">📷 Grayscale</div>', unsafe_allow_html=True)

    with p2:
        st.markdown('<div class="pipeline-card">🌫 Blur</div>', unsafe_allow_html=True)

    with p3:
        st.markdown('<div class="pipeline-card">📈 Log Transform</div>', unsafe_allow_html=True)

    with p4:
        st.markdown('<div class="pipeline-card">🔍 Edge Detection</div>', unsafe_allow_html=True)

    with p5:
        st.markdown('<div class="pipeline-card">🧠 ORB Analysis</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================
    # METRICS
    # ==========================

    r1,r2,r3,r4 = st.columns(4)

    with r1:
        st.metric(
            "Detected Features",
            crack_score
        )

    with r2:
        st.metric(
            "Severity",
            severity
        )

    with r3:
        st.metric(
            "Confidence",
            f"{confidence}%"
        )

    with r4:
        st.metric(
            "Crack Area",
            f"{crack_percentage}%"
        )

    # ==========================
    # STATUS
    # ==========================

    if severity == "LOW":
        st.success(
            f"{severity_color} Low Crack Severity Detected"
        )

    elif severity == "MEDIUM":
        st.warning(
            f"{severity_color} Medium Crack Severity Detected"
        )

    else:
        st.error(
            f"{severity_color} High Crack Severity Detected"
        )

    # ==========================
    # IMAGE TABS
    # ==========================

    tab1,tab2,tab3,tab4 = st.tabs([
        "📷 Original",
        "🔍 Edges",
        "🎯 Overlay",
        "🧠 Final Result"
    ])

    with tab1:
        st.image(
            image,
            use_container_width=True
        )

    with tab2:
        st.image(
            edges,
            use_container_width=True
        )

    with tab3:
        st.image(
            overlay,
            use_container_width=True
        )

    with tab4:
        st.image(
            featured_img,
            use_container_width=True
        )

    # ==========================
    # GRAPH
    # ==========================

    chart_data = pd.DataFrame({
        "Step":[1,2,3,4,5],
        "Features":[
            crack_score*0.2,
            crack_score*0.4,
            crack_score*0.6,
            crack_score*0.8,
            crack_score
        ]
    })

    st.markdown("## 📈 Crack Analysis Graph")

    st.line_chart(
        chart_data.set_index("Step"),
        use_container_width=True
    )

    # ==========================
    # IMAGE INFO
    # ==========================

    st.markdown("## 🖼 Image Information")

    i1,i2,i3 = st.columns(3)

    with i1:
        st.metric(
            "Width",
            image_np.shape[1]
        )

    with i2:
        st.metric(
            "Height",
            image_np.shape[0]
        )

    with i3:
        st.metric(
            "Channels",
            image_np.shape[2]
        )

    # ==========================
    # SUMMARY TABLE
    # ==========================

    st.markdown("## 📊 Detection Summary")

    summary = pd.DataFrame({
        "Parameter":[
            "Detected Features",
            "Severity",
            "Confidence",
            "Crack Percentage",
            "Image Height",
            "Image Width",
            "ORB Features"
        ],

        "Value":[
            crack_score,
            severity,
            f"{confidence}%",
            f"{crack_percentage}%",
            image_np.shape[0],
            image_np.shape[1],
            orb_features
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True
    )

    # ==========================
    # DOWNLOAD IMAGE
    # ==========================

    result_rgb = cv2.cvtColor(
        featured_img,
        cv2.COLOR_BGR2RGB
    )

    _, buffer = cv2.imencode(
        ".png",
        result_rgb
    )

    st.download_button(
        label="📥 Download Result Image",
        data=buffer.tobytes(),
        file_name="crack_detection_result.png",
        mime="image/png"
    )

    # ==========================
    # DOWNLOAD CSV REPORT
    # ==========================

    csv = summary.to_csv(index=False)

    st.download_button(
        label="📄 Download CSV Report",
        data=csv,
        file_name="crack_report.csv",
        mime="text/csv"
    )

    # ==========================
    # SAVE RESULT
    # ==========================

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    save_path = f"saved_results/result_{timestamp}.png"

    cv2.imwrite(
        save_path,
        cv2.cvtColor(featured_img, cv2.COLOR_RGB2BGR)
    )

    st.success("💾 Result Saved Successfully")

    # ==========================
    # SAVED FILES
    # ==========================

    st.markdown("## 📁 Saved Results")

    files = os.listdir("saved_results")

    if files:

        file_df = pd.DataFrame({
            "Saved Files": files
        })

        st.dataframe(
            file_df,
            use_container_width=True
        )

# ==========================
# FOOTER
# ==========================

st.markdown("---")

st.markdown("""
<div class="footer">
🚀 Developed using Python • OpenCV • Streamlit • Computer Vision
</div>
""", unsafe_allow_html=True)

