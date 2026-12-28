import os
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

import streamlit as st
from PIL import Image
from ultralytics import YOLO
from collections import Counter

st.set_page_config(page_title="Food Recognition AI", page_icon="🍽️")
st.title("🍽️ Food Recognition & Detection App")
st.write("Koi bhi khane ki tasveer upload karein, AI food items aur drinks ko pehchan kar dikhayega.")

# Official COCO dataset mein maujood Food & Drink Class IDs
FOOD_CLASS_IDS = [
    39,  # bottle
    40,  # wine glass
    41,  # cup
    45,  # bowl
    46,  # banana
    47,  # apple
    48,  # sandwich
    49,  # orange
    50,  # broccoli
    51,  # carrot
    52,  # hot dog
    53,  # pizza
    54,  # donut
    55   # cake
]

@st.cache_resource
def load_model():
    # Pre-trained YOLOv8 Small model (High accuracy ke liye)
    return YOLO("yolov8s.pt")

model = load_model()

conf_threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
uploaded_file = st.file_uploader("Food Image Upload Karein", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Food items detect ho rahay hain..."):
        # Sirf food aur drink classes detect karega
        results = model.predict(source=image, conf=conf_threshold, classes=FOOD_CLASS_IDS)
        res = results[0]

        annotated_img = res.plot()[:, :, ::-1]
        st.image(annotated_img, caption="Detected Food Items", use_container_width=True)

        detected_ids = [int(c) for c in res.boxes.cls]
        if detected_ids:
            counts = Counter([model.names[i] for i in detected_ids])
            st.subheader("Detected Food & Drinks:")
            for food, count in counts.items():
                st.write(f"- **{food.capitalize()}**: {count}")
        else:
            st.warning("Is tasveer mein koi food item detect nahi hua. Confidence kam kar ke try karein.")


