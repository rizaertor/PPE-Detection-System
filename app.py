
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter
import pandas as pd
import os

st.set_page_config(
    page_title="PPE Detection System",
    page_icon="🏗️",
    layout="wide"
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt")

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

st.title("🏗️ PPE Detection System")
st.write("AI-powered construction safety equipment detection")
st.divider()

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please check the model path.")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader(
    "Upload a construction site image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    if st.button("Detect Objects", type="primary"):

        with st.spinner("Detecting objects..."):

            results = model.predict(
                source=image,
                conf=0.25,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            detected_image = Image.fromarray(
                result.plot()[:, :, ::-1]
            )

            with col2:
                st.subheader("Detection Results")
                st.image(detected_image, use_container_width=True)

            boxes = result.boxes

            class_counts = Counter()
            detection_data = []

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                class_counts[class_name] += 1

                detection_data.append({
                    "Object": class_name,
                    "Confidence": round(confidence, 3)
                })

            st.divider()
            st.subheader("Detection Summary")

            c1, c2 = st.columns(2)

            c1.metric("Total Objects Detected", len(boxes))
            c2.metric("Different Classes", len(class_counts))

            if detection_data:
                st.dataframe(
                    pd.DataFrame(detection_data),
                    use_container_width=True
                )

                st.subheader("Objects by Category")
                st.bar_chart(
                    pd.Series(class_counts, name="Count")
                )
            else:
                st.info("No objects detected in this image.")

            import io

            output = io.BytesIO()
            detected_image.save(output, format="PNG")

            st.download_button(
                label="Download Detection Result",
                data=output.getvalue(),
                file_name="ppe_detection_result.png",
                mime="image/png"
            )

st.divider()
st.caption("YOLO11 Nano | Construction PPE Detection | Deep Learning Project")
