import streamlit as st
import numpy as np

from PIL import Image
from tensorflow.keras.models import load_model


MODEL_PATH = "model/fruit_classifier.keras"
IMAGE_SIZE = (224, 224)


st.set_page_config(
    page_title="Clasificador de Frutas",
    layout="centered"
)

st.title("Clasificador de frutas maduras o dañadas")
st.write(
    "Sube una imagen de una fruta y el sistema intentará clasificarla "
    "como madura o dañada usando inteligencia artificial."
)

@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

try:
    model = load_trained_model()

    uploaded_file = st.file_uploader(
        "Sube una imagen",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        st.subheader("Imagen cargada")
        st.image(image, use_container_width=True)

        processed_image = preprocess_image(image)

        prediction = model.predict(processed_image)[0][0]

        if prediction >= 0.5:
            result = "Madura"
            confidence = prediction * 100
        else:
            result = "Dañada"
            confidence = (1 - prediction) * 100

        st.subheader("Resultado")
        st.success(f"La fruta parece estar: {result}")
        st.write(f"Confianza del modelo: {confidence:.2f}%")

        st.info(
            "Recuerda que este resultado depende de la calidad y cantidad "
            "de imágenes usadas para entrenar el modelo."
        )

except Exception as error:
    st.error("No se puede cargar o procesar el modelo")
    st.write("Primero se debe entrenar el modelo ejecutando: ")
    st.code("python train_model.py")
    st.write(error)