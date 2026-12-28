import os
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

import streamlit as st
from PIL import Image
from ultralytics import YOLO
from collections import Counter

st.set_page_config(page_title="Food Recognition AI", page_icon="🍽️")
st.title("🍽️ Food Recognition & Detection App")
st.write("Koi bhi khane ki tasveer upload karein, AI food items pehchan kar dikhayega.")

@st.cache_resource
def load_model():
    return YOLO("food_recognition_yolov8.pt")

model = load_model()

# Model ki trained classes dikhayein taake verify ho sake
with st.expander("Model ki Trained Classes Dekhein"):
    st.write(list(model.names.values()))

# Default confidence 0.05 aur minimum 0.01 rakha hai
conf_threshold = st.slider("Confidence Threshold", 0.01, 0.90, 0.05, 0.01)
uploaded_file = st.file_uploader("Food Image Upload Karein", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    # RGB mein convert karein taake PNG/RGBA ka masla na aaye
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Food items detect ho rahay hain..."):
        results = model.predict(source=image, conf=conf_threshold)
        res = results[0]

        annotated_img = res.plot()[:, :, ::-1]
        st.image(annotated_img, caption="Detected Food Items", use_container_width=True)

        detected_ids = [int(c) for c in res.boxes.cls]
        if detected_ids:
            counts = Counter([model.names[i] for i in detected_ids])
            st.subheader("Detected Items:")
            for food, count in counts.items():
                st.write(f"- **{food}**: {count}")
        else:
            st.warning("Koi item detect nahi hua. Slider ko 0.01 par kar ke check karein.")

