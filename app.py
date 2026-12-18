import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(page_title="Klasifikasi Uang Rupiah", page_icon="💵", layout="centered")

st.title("💵 Klasifikasi Nominal Uang Kertas Rupiah")
st.write("Upload foto atau ambil lewat kamera uang kertas Rupiah emisi 2022 untuk mendeteksi nominalnya.")

# Sidebar pengaturan threshold
st.sidebar.header("⚙️ Pengaturan Deteksi")
CONFIDENCE_THRESHOLD = st.sidebar.slider(
    "Minimal Keyakinan (%)",
    min_value=50,
    max_value=95,
    value=80,
    step=5,
    help="Jika keyakinan model di bawah angka ini, gambar dianggap bukan uang kertas Rupiah."
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_rupiah.keras")

model = load_model()

# WAJIB sama persis dengan urutan train_generator.class_indices di Colab
CLASS_NAMES = ['10 k', '100 k', '1k', '20 K', '2k', '50 K', '5k']
LABEL_MAP = {
    '1k': 'Rp1.000',
    '2k': 'Rp2.000',
    '5k': 'Rp5.000',
    '10 k': 'Rp10.000',
    '20 K': 'Rp20.000',
    '50 K': 'Rp50.000',
    '100 k': 'Rp100.000'
}

# Tambahan fitur kamera + tetap bisa upload file
kamera = st.camera_input("Ambil foto lewat kamera (opsional)")
uploaded_file = st.file_uploader("Atau pilih foto uang kertas (JPG/JPEG/PNG)", type=["jpg", "jpeg", "png"])

sumber = kamera if kamera is not None else uploaded_file

if sumber is not None:
    image = Image.open(sumber)
    image = ImageOps.exif_transpose(image).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    if st.button("Identifikasi Nominal"):
        with st.spinner("Sedang menganalisis..."):
            img_array = tf.keras.utils.img_to_array(image)
            img_resized = tf.image.resize(img_array, (150, 150)).numpy()
            img_normalized = img_resized / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)

            preds = model.predict(img_batch, verbose=0)[0]
            idx = int(np.argmax(preds))
            pred_class = CLASS_NAMES[idx]
            confidence = float(preds[idx] * 100)

        if confidence < CONFIDENCE_THRESHOLD:
            st.warning(
                f"⚠️ **Objek tidak terdeteksi sebagai uang kertas Rupiah.**\n\n"
                f"Tingkat kemiripan tertinggi hanya **{confidence:.2f}%** "
                f"(di bawah batas minimal **{CONFIDENCE_THRESHOLD}%**)."
            )
        else:
            st.success(f"✅ **Hasil Prediksi: {LABEL_MAP[pred_class]}** (Keyakinan: {confidence:.2f}%)")

        with st.expander("Lihat detail probabilitas semua kelas"):
            sorted_idx = np.argsort(preds)[::-1]
            for i in sorted_idx:
                name = CLASS_NAMES[i]
                prob = float(preds[i])
                st.progress(min(max(prob, 0.0), 1.0), text=f"{LABEL_MAP[name]}: {prob*100:.2f}%")