# Clasificador de frutas: maduras o dañadas

Es un proyecto de visión por computadora hecho con Python, TensorFlow y Streamlit para clasificar imágenes de frutas en dos categorías: maduras o dañadas

## Estructura del proyecto

- `app.py`: es la aplicación web para hacer predicciones
- `train_model.py`: es el script para entrenar el modelo
- `model/fruit_classifier.keras`: modelo entrenado guardado en formato Keras
- `dataset/`: imágenes organizadas para entrenamiento, validación y prueba
- `requirements.txt`: dependencias del proyecto

## Requisitos

- Python 3.10 o superior
- pip

## Instalación

1. Clona el repositorio.
2. Crea y activa un entorno virtual.
3. Instala las dependencias:

```bash
pip install -r requirements.txt
```

## Cómo ejecutar la aplicación

Si ya tienes el modelo entrenado en `model/fruit_classifier.keras`, ejecuta:

```bash
streamlit run app.py
```

Después abre la dirección que aparezca en la terminal, normalmente `http://localhost:8501`.

## Cómo entrenar el modelo

El entrenamiento usa las carpetas dentro de `dataset/`.

La estructura esperada es esta:

```text
dataset/
	train/
		danada/
		madura/
	validation/
		danada/
		madura/
	test/
		danada/
		madura/
```

Para entrenar, ejecuta:

```bash
python train_model.py
```

Al terminar, se guardará el modelo en `model/fruit_classifier.keras`.

## Notas

- Si eliminas `model/fruit_classifier.keras`, la app de Streamlit no podrá cargar el modelo
- El archivo `model/accuracy.png` se genera automáticamente durante el entrenamiento

