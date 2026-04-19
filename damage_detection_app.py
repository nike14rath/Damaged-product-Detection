import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import uuid
import datetime

st.set_page_config(page_title="Damage Detection", page_icon="🔍")

st.title("🔍 Product Damage Detection")
st.write("Upload a product image to check if it's damaged. If damage is found, you can initiate a return.")

# ── Load Model ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    # return tf.keras.models.load_model("damage_detection_model.keras")
    return tf.keras.models.load_model("my_model.h5")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.info("Make sure `damage_detection_model.keras` is in the same folder as this app.")
    st.stop()

# ── Customer Info ───────────────────────────────────────────────────────────
st.subheader("Customer Information")
col1, col2 = st.columns(2)
with col1:
    customer_name = st.text_input("Customer Name")
    order_id      = st.text_input("Order ID")
with col2:
    product_name  = st.text_input("Product Name")
    email         = st.text_input("Email Address")

# ── Image Upload ─────────────────────────────────────────────────────────────
st.subheader("Upload Product Image")
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Inspect Product"):
        if not customer_name or not order_id or not product_name:
            st.warning("Please fill in all customer details before inspecting.")
        else:
            with st.spinner("Analyzing image..."):
                img_array = np.array(image.resize((224, 224)), dtype=np.float32) / 255.0
                img_array = np.expand_dims(img_array, axis=0)
                score = float(model.predict(img_array, verbose=0)[0][0])
                is_damaged = score >= 0.5
                confidence = score if is_damaged else 1 - score

            st.divider()

            # ── Result ───────────────────────────────────────────────────────
            if is_damaged:
                st.error(f"⚠️ **Damage Detected** — Confidence: {confidence*100:.1f}%")
            else:
                st.success(f"✅ **No Damage Found** — Confidence: {confidence*100:.1f}%")

            st.progress(confidence, text=f"Model confidence: {confidence*100:.1f}%")

            # ── Return Process (only if damaged) ─────────────────────────────
            if is_damaged:
                st.subheader("Initiate Return")
                reason = st.selectbox("Reason for Return", [
                    "Physical Damage", "Transit Damage",
                    "Manufacturing Defect", "Cosmetic Damage"
                ])
                refund_type = st.selectbox("Preferred Resolution", [
                    "Full Refund", "Replacement", "Store Credit"
                ])
                notes = st.text_area("Additional Notes (optional)")

                if st.button("Submit Return Request"):
                    return_id = f"RET-{datetime.date.today().strftime('%Y%m%d')}-{str(uuid.uuid4())[:6].upper()}"
                    pickup    = datetime.date.today() + datetime.timedelta(days=2)
                    resolved  = datetime.date.today() + datetime.timedelta(days=5)

                    st.success(f"Return submitted! Your Return ID: **{return_id}**")
                    st.write("**Return Summary**")
                    st.table({
                        "Field": ["Customer", "Order ID", "Product", "Email", "Reason", "Resolution", "Pickup By", "Resolved By"],
                        "Value": [customer_name, order_id, product_name, email, reason, refund_type,
                                  pickup.strftime("%d %b %Y"), resolved.strftime("%d %b %Y")]
                    })