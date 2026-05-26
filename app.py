import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd
import altair as alt
from tensorflow.keras.preprocessing import image
from PIL import Image

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Road Damage Detection System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# CUSTOM STYLE INJECTION (CSS)
# =========================
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Typography */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Card Graphic style */
    .header-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        color: #f8fafc;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    
    .header-banner::before {
        content: "";
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 60%);
        pointer-events: none;
    }
    
    .header-banner h1 {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
        background: linear-gradient(to right, #ffffff, #c7d2fe, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .header-banner p {
        font-size: 1.1rem;
        font-weight: 400;
        margin-top: 0.5rem;
        margin-bottom: 0;
        color: #94a3b8;
    }

    /* Cards */
    .dashboard-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .dashboard-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 20px -8px rgba(0,0,0,0.15);
        border-color: rgba(99, 102, 241, 0.3);
    }
    
    .card-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 1rem;
        color: var(--text-color);
        display: flex;
        align-items: center;
        gap: 0.5rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.1);
        padding-bottom: 0.5rem;
    }
    
    /* Metrics Flexbox Grid */
    .metrics-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    
    .metric-item {
        flex: 1;
        min-width: 150px;
        padding: 1.25rem 1rem;
        border-radius: 12px;
        text-align: center;
        background: rgba(128, 128, 128, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.1);
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.25rem;
    }
    
    .metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Severity Badge & Text Colors */
    .badge-high {
        color: #ef4444 !important;
        font-weight: 800;
    }
    .badge-medium {
        color: #f59e0b !important;
        font-weight: 800;
    }
    .badge-low {
        color: #10b981 !important;
        font-weight: 800;
    }
    
    /* Recommendations Box */
    .recommendation-box {
        padding: 1.25rem;
        border-radius: 12px;
        margin-top: 1rem;
        border-left: 5px solid;
    }
    
    .rec-high-box {
        background-color: rgba(239, 68, 68, 0.08);
        border-color: #ef4444;
        color: var(--text-color);
    }
    .rec-medium-box {
        background-color: rgba(245, 158, 11, 0.08);
        border-color: #f59e0b;
        color: var(--text-color);
    }
    .rec-low-box {
        background-color: rgba(16, 185, 129, 0.08);
        border-color: #10b981;
        color: var(--text-color);
    }
    
    .rec-header {
        font-weight: 700;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .rec-body {
        font-size: 0.95rem;
        line-height: 1.5;
        white-space: pre-line;
    }
    
    /* Drag & Drop Hint */
    .upload-hint {
        padding: 0.75rem;
        border-radius: 10px;
        background: rgba(128, 128, 128, 0.03);
        border: 1px dashed rgba(128, 128, 128, 0.2);
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: -10px;
        margin-bottom: 1.5rem;
    }

    /* About cards */
    .about-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 1.5rem;
        margin-top: 1rem;
    }
    
    .about-item-card {
        background: rgba(128, 128, 128, 0.03);
        border: 1px solid rgba(128, 128, 128, 0.1);
        border-radius: 14px;
        padding: 1.5rem;
        border-top: 4px solid #6366f1;
        transition: transform 0.2s ease;
    }
    
    .about-item-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
    }
    
    .about-item-card h3 {
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        color: var(--text-color);
    }
    
    .about-item-card p, .about-item-card li {
        font-size: 0.92rem;
        line-height: 1.6;
        color: var(--text-color);
        opacity: 0.85;
    }

    .about-item-card ul {
        margin: 0;
        padding-left: 1.2rem;
    }

    .about-item-card li {
        margin-bottom: 0.5rem;
    }
    
    /* Status Badge styling */
    .status-badge {
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(16, 185, 129, 0.1);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.25);
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }
    
    /* Blinking green dot */
    .dot {
        height: 6px;
        width: 6px;
        background-color: #10b981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 8px #10b981;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL & CONFIG (CACHED)
# =========================
@st.cache_resource
def load_road_model():
    model = tf.keras.models.load_model("road_damage_model.h5")
    with open("label_mapping.json", "r") as f:
        label_map = json.load(f)
    # Reverse Mapping
    class_names = {v:k for k,v in label_map.items()}
    return model, class_names

try:
    model, class_names = load_road_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Error loading model: {e}")

# =========================
# HEADER GRAPHIC
# =========================
st.markdown("""
<div class="header-banner">
    <h1>AI-Based Road Damage Detection System</h1>
    <p>Smart City Infrastructure Monitoring using Convolutional Neural Networks (CNN)</p>
</div>
""", unsafe_allow_html=True)

# =========================
# INTERACTIVE SIDEBAR
# =========================
with st.sidebar:
    st.markdown('<div style="margin-top: 1rem;"></div>', unsafe_allow_html=True)
    st.markdown('### 🛠️ Pipeline Controls', unsafe_allow_html=True)
    
    # System Status Card
    st.markdown("""
    <div style="background: rgba(128,128,128,0.05); padding: 1rem; border-radius: 12px; border: 1px solid rgba(128,128,128,0.1); margin-bottom: 1.5rem;">
        <span style="font-size: 0.85rem; color: #64748b; font-weight: 600; text-transform: uppercase;">System Status</span>
        <div style="margin-top: 0.25rem; display: flex; align-items: center; justify-content: space-between;">
            <span style="font-weight: 700; font-size: 0.95rem;">Model Server</span>
            <span class="status-badge"><span class="dot"></span>Online</span>
        </div>
        <div style="margin-top: 0.5rem; font-size: 0.8rem; color: #64748b;">
            • Model: road_damage_model.h5<br/>
            • Classes: Crack, Manhole, Pothole<br/>
            • Architecture: CNN (Keras)
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('**1. Select Image Source:**')
    source_option = st.radio(
        "Source Select", 
        ["Upload from Device", "Choose Demo Image"], 
        label_visibility="collapsed"
    )
    
    st.markdown('<div style="margin-top: 1rem;"></div>', unsafe_allow_html=True)
    
    demo_selected = None
    if source_option == "Choose Demo Image":
        st.markdown('**2. Choose Demo Image:**')
        demo_option = st.selectbox(
            "Demo Choice",
            ["Pothole (Severity: High)", "Crack (Severity: Medium)", "Manhole (Severity: Low)"],
            label_visibility="collapsed"
        )
        if "Pothole" in demo_option:
            demo_selected = "demo_images/pothole.png"
        elif "Crack" in demo_option:
            demo_selected = "demo_images/crack.png"
        else:
            demo_selected = "demo_images/manhole.png"
            
    st.markdown('<div style="margin-top: 1.5rem;"></div>', unsafe_allow_html=True)
    st.markdown('**3. Detection Parameters:**')
    threshold = st.slider(
        "Confidence Threshold (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        help="Alert triggers if the model prediction confidence falls below this value."
    )

# =========================
# TABS SYSTEM
# =========================
tab1, tab2 = st.tabs(["🔍 Detection Dashboard", "ℹ️ About the Project"])

# -------------------------
# TAB 1: DETECTION DASHBOARD
# -------------------------
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")
    
    img = None
    
    # Column 1: Input & Upload Preview
    with col1:
        st.markdown('<div class="card-title">📥 Input Selection</div>', unsafe_allow_html=True)
        
        if source_option == "Upload from Device":
            uploaded_file = st.file_uploader(
                "Upload a road image",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed"
            )
            st.markdown('<div class="upload-hint">Drag and drop file here • JPG, JPEG, PNG (Max 200MB)</div>', unsafe_allow_html=True)
            
            if uploaded_file is not None:
                img = Image.open(uploaded_file)
        else:
            # Demo image mode
            if demo_selected:
                try:
                    img = Image.open(demo_selected)
                except Exception as e:
                    st.error(f"Error loading demo image: {e}")
                    
        # Image Preview Block
        if img is not None:
            st.markdown('<div class="card-title">🖼️ Uploaded Image Preview</div>', unsafe_allow_html=True)
            st.image(
                img,
                caption="Road Image for CNN Analysis",
                use_container_width=True
            )
        else:
            st.markdown(
                """
                <div style="text-align: center; padding: 5rem 2rem; border: 2px dashed rgba(128,128,128,0.2); border-radius: 16px; background: rgba(128,128,128,0.02);">
                    <h3 style="color: #64748b; margin-bottom: 0.5rem; font-weight: 600;">No Road Image Loaded</h3>
                    <p style="color: #64748b; font-size: 0.9rem; max-width: 320px; margin: 0 auto;">
                        Please upload an image from your device or select a pre-loaded sample from the sidebar to run the prediction pipeline.
                    </p>
                </div>
                """, 
                unsafe_allow_html=True
            )

    # Column 2: Results & Analytics
    with col2:
        if img is not None and model_loaded:
            # PREPROCESS IMAGE
            img_resized = img.resize((128, 128))
            img_array = image.img_to_array(img_resized)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # PREDICTION RUN
            with st.spinner("Analyzing road features..."):
                prediction = model.predict(img_array)
                predicted_index = np.argmax(prediction)
                predicted_class = class_names[predicted_index]
                confidence = float(np.max(prediction) * 100)
                
            # SEVERITY CONFIG
            if predicted_class == "pothole":
                severity = "High"
                badge_class = "badge-high"
                rec_class = "rec-high-box"
                rec_title = "Immediate maintenance recommended."
                rec_desc = "High-risk road condition detected.\nPotential danger to vehicles and public safety."
            elif predicted_class == "crack":
                severity = "Medium"
                badge_class = "badge-medium"
                rec_class = "rec-medium-box"
                rec_title = "Repair recommended soon."
                rec_desc = "Road condition may worsen over time."
            else:
                severity = "Low"
                badge_class = "badge-low"
                rec_class = "rec-low-box"
                rec_title = "Low-risk road condition detected."
                rec_desc = "Routine monitoring recommended."
                
            # 1. Prediction Area Card
            st.markdown('<div class="card-title">🎯 Prediction Results</div>', unsafe_allow_html=True)
            
            # Interactive Threshold Warning
            if confidence < threshold:
                st.warning(f"⚠️ Confidence level ({confidence:.1f}%) is below your slider threshold ({threshold}%). Results should be interpreted with caution.")
                
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="metrics-row">
                    <div class="metric-item">
                        <div class="metric-value">{predicted_class.capitalize()} Detected</div>
                        <div class="metric-label">Prediction</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{confidence:.1f}%</div>
                        <div class="metric-label">Confidence</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value {badge_class}">{severity}</div>
                        <div class="metric-label">Severity Level</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # 2. Recommendations Card
            st.markdown('<div class="card-title">📋 Maintenance Advisor</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="recommendation-box {rec_class}">
                <div class="rec-header">⚠️ {rec_title}</div>
                <div class="rec-body">{rec_desc}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # 3. Visualization Area Card (Altair horizontal bar chart)
            st.markdown('<div class="card-title">📊 Confidence Distribution</div>', unsafe_allow_html=True)
            
            probs = prediction[0]
            labels = [class_names[i].capitalize() for i in range(len(probs))]
            df_probs = pd.DataFrame({
                'Damage Type': labels,
                'Probability (%)': probs * 100
            })
            
            # Add field to highlight predicted class in chart
            df_probs['IsPredicted'] = [class_names[i] == predicted_class for i in range(len(probs))]
            
            # Altair Chart construction
            chart = alt.Chart(df_probs).mark_bar(
                cornerRadiusTopRight=6,
                cornerRadiusBottomRight=6
            ).encode(
                x=alt.X('Probability (%):Q', scale=alt.Scale(domain=[0, 100])),
                y=alt.Y('Damage Type:N', sort='-x', title=None),
                color=alt.condition(
                    alt.datum.IsPredicted == True,
                    alt.value('#6366f1'),  # Violet accent
                    alt.value('#cbd5e1')   # Neutral gray
                ),
                tooltip=['Damage Type', alt.Tooltip('Probability (%):Q', format='.1f')]
            ).properties(
                height=160
            ).configure_axis(
                grid=True,
                labelFontSize=11,
                titleFontSize=12
            ).configure_view(
                strokeWidth=0
            )
            
            st.altair_chart(chart, use_container_width=True)
            
        else:
            st.markdown('<div class="card-title">🎯 Prediction & Analytics</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div style="text-align: center; padding: 7rem 2rem; border: 1px solid rgba(128,128,128,0.15); border-radius: 16px; background: rgba(128,128,128,0.02);">
                    <span style="font-size: 2.5rem; display: block; margin-bottom: 1rem;">📊</span>
                    <h3 style="color: #64748b; margin-bottom: 0.5rem; font-weight: 600;">Awaiting Pipeline Trigger</h3>
                    <p style="color: #64748b; font-size: 0.9rem; max-width: 320px; margin: 0 auto;">
                        Predictions, probability confidence distribution graphs, and repair recommendations will display here once an image is loaded.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

# -------------------------
# TAB 2: ABOUT THE PROJECT
# -------------------------
with tab2:
    st.markdown("""
    <div class="about-container">
        <div class="about-item-card" style="border-top-color: #ef4444;">
            <h3>🛣️ Why Road Monitoring Matters</h3>
            <p>Road damage monitoring is essential for maintaining safe, smart, and efficient transit networks. Manual inspections are sluggish, hazardous, and expensive. Delays in addressing road distresses lead to:</p>
            <ul>
                <li><strong>Road Accidents:</strong> Sudden swerves to avoid potholes cause severe collisions and structural highway hazards.</li>
                <li><strong>Vehicle Maintenance Issues:</strong> Sharp impacts tear tires, bend rims, stress steering mechanisms, and increase shock absorption wear.</li>
                <li><strong>Compounding Damage:</strong> Unsealed pavement cracks expand rapidly under thermal changes and rain, costing up to 10x more to repair if left untreated.</li>
            </ul>
        </div>
        <div class="about-item-card" style="border-top-color: #6366f1;">
            <h3>🧠 CNNs in Computer Vision</h3>
            <p>Convolutional Neural Networks (CNNs) have revolutionized infrastructure scanning by automating visual feature learning directly from pixel arrays:</p>
            <ul>
                <li><strong>Layered Learning:</strong> Early neural layers extract edges and surface textures; deeper layers compile these features into shapes (cracks, voids, manhole patterns).</li>
                <li><strong>Spatial Patterning:</strong> CNNs locate distress markers regardless of their orientation, lighting angles, or distance from the camera.</li>
                <li><strong>Efficient Pipelines:</strong> Deep models execute inference in milliseconds, enabling automated real-time scanning.</li>
            </ul>
        </div>
        <div class="about-item-card" style="border-top-color: #10b981;">
            <h3>🏢 Practical Industry Applications</h3>
            <p>Automated classification pipelines are utilized in modern logistics and public work departments worldwide:</p>
            <ul>
                <li><strong>Smart City Fleets:</strong> Cameras mounted on buses and waste vehicles scan municipality routes daily.</li>
                <li><strong>Highway Audits:</strong> High-speed survey vehicles scan national highway arteries at cruising speeds.</li>
                <li><strong>Drone Surveillance:</strong> Remote aerial UAVs survey bridges, overpasses, and rural tracks.</li>
                <li><strong>Dynamic Dispatch:</strong> Classification data automatically logs maintenance tickets, scheduling and routing repair crews efficiently.</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)