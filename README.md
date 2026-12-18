# ACA 1 · Clasificación de sentimiento en Amazon Reviews 2023

Proyecto integrador — **Aprendizaje Automático & Redes Neuronales** (CUN, Especialización en IA).
Tema 1: *E-Commerce & NLP* — clasificación de sentimiento (negativo / neutro / positivo) en reseñas masivas.

**Integrantes:** Edison Fernando Torres Bastidas · Ivisney Berrocal Rodríguez · Marco Esnneidy Copete Benavides · Yenny Liliana Leon Zapata · William Mora Ariza

## Datos
[Amazon Reviews 2023 (McAuley Lab, Hugging Face)](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
Se integran **reseñas + catálogo de productos** (join por `parent_asin`) de 3 categorías: All_Beauty,
Health_and_Personal_Care y Digital_Music → **1.326.083 reseñas** y **243.420 productos**.
Muestra estratificada de modelado: 199.889 reseñas (train 139.922 /
val 19.989 / test 39.978).

## Resultados en test

| Modelo | Accuracy | F1-macro | F1-ponderado | Recall neg. | Recall neutro | ROC-AUC | Entren. (s) | ms/reseña |
|---|---|---|---|---|---|---|---|---|
| Regresión Logística | 0.878 | **0.743** | 0.885 | 0.833 | 0.555 | 0.946 | 12 | 0.001 |
| LightGBM | 0.885 | **0.743** | 0.889 | 0.839 | 0.489 | 0.946 | 656 | 0.128 |
| BiGRU (red neuronal) | 0.877 | **0.752** | 0.889 | 0.793 | 0.661 | 0.955 | 2511 | 0.648 |

Mejor modelo por F1-macro: **BiGRU (red neuronal)**.

## Estructura
```
ACA1_AmazonReviews_ML.ipynb   notebook: EDA, preprocesamiento, 3 modelos, evaluación
app.py                        app Streamlit (simulador, lote CSV, comparativa, EDA)
requirements.txt              dependencias de la app (requirements-notebook.txt para el notebook)
src/descargar_datos.py        descarga en streaming desde Hugging Face -> data/*.parquet
src/preprocesamiento.py       limpieza de texto e ingeniería de variables (compartido notebook/app)
src/modelo_rnn.py             vocabulario + red BiGRU en PyTorch
src/construir_notebook.py     genera el notebook
src/generar_poster.py         genera reports/Poster_ACA1_AmazonReviews.pdf
models/                       modelos entrenados + metricas.json
reports/                      figuras, capturas, póster y guion del video
```

## Reproducir
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-notebook.txt
python src/descargar_datos.py                # ~1 GB de descarga, genera data/reviews.parquet y data/meta.parquet
jupyter nbconvert --to notebook --execute --inplace ACA1_AmazonReviews_ML.ipynb
streamlit run app.py
```
La app solo necesita `models/`, `data/ejemplos_test.csv` y `reports/figures/` (no necesita los parquet).

## Despliegue en Streamlit Community Cloud
1. Subir este repositorio a GitHub (los parquet grandes están en `.gitignore`).
2. En https://share.streamlit.io → *New app* → seleccionar el repo, rama y `app.py`.
3. Python 3.12. La primera instalación de PyTorch (CPU) tarda unos minutos.
