"""Genera README.md y reports/Guion_Video_Sustentacion.md con las métricas reales de metricas.json."""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
met = json.load(open(os.path.join(BASE, "models", "metricas.json"), encoding="utf-8"))
comp = {d["Modelo"]: d for d in met["comparativa"]}
r = met["resumen"]
MEJOR = met["mejor_modelo"]
LR, LG, NN = "Regresión Logística", "LightGBM", "BiGRU (red neuronal)"
miles = lambda n: f"{n:,}".replace(",", ".")


def fila(n):
    d = comp[n]
    return (f"| {n} | {d['Accuracy']:.3f} | **{d['F1-macro']:.3f}** | {d['F1-ponderado']:.3f} | {d['Recall negativo']:.3f} | "
            f"{d['Recall neutro']:.3f} | {d['ROC-AUC (OvR)']:.3f} | {d['Entrenamiento (s)']:.0f} | {d['Latencia (ms/reseña)']:.3f} |")


tabla = ("| Modelo | Accuracy | F1-macro | F1-ponderado | Recall neg. | Recall neutro | ROC-AUC | Entren. (s) | ms/reseña |\n"
         "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(fila(n) for n in (LR, LG, NN)))

readme = f"""# ACA 1 · Clasificación de sentimiento en Amazon Reviews 2023

Proyecto integrador — **Aprendizaje Automático & Redes Neuronales** (CUN, Especialización en IA).
Tema 1: *E-Commerce & NLP* — clasificación de sentimiento (negativo / neutro / positivo) en reseñas masivas.

**Integrantes:** Edison Fernando Torres Bastidas · Ivisney Berrocal Rodríguez · Marco Esnneidy Copete Benavides · Yenny Liliana Leon Zapata · William Mora Ariza

## Datos
[Amazon Reviews 2023 (McAuley Lab, Hugging Face)](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
Se integran **reseñas + catálogo de productos** (join por `parent_asin`) de 3 categorías: All_Beauty,
Health_and_Personal_Care y Digital_Music → **{miles(r['n_resenas_total'])} reseñas** y **{miles(r['n_productos'])} productos**.
Muestra estratificada de modelado: {miles(r['n_modelado'])} reseñas (train {miles(r['split']['train'])} /
val {miles(r['split']['val'])} / test {miles(r['split']['test'])}).

## Resultados en test

{tabla}

Mejor modelo por F1-macro: **{MEJOR}**.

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
python -m venv .venv && .venv\\Scripts\\activate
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
"""
open(os.path.join(BASE, "README.md"), "w", encoding="utf-8").write(readme)

guion = f"""# Guion — Video de sustentación (objetivo: 4 min 30 s)

> Consejo: grabar pantalla con OBS o la grabadora de Windows (Win+Alt+R), cámara en esquina. Publicar en YouTube
> (público o no listado) y pegar el enlace en `src/generar_poster.py` (ENLACES) antes de regenerar el póster.

| Tiempo | Pantalla | Qué decir |
|---|---|---|
| 0:00–0:30 | Póster (encabezado) | Presentación del equipo. "Un marketplace recibe miles de reseñas al día; en muchos canales no hay estrellas. Nuestra pregunta: ¿podemos detectar automáticamente si un cliente está satisfecho, neutral o insatisfecho para actuar a tiempo?" |
| 0:30–1:15 | Notebook: integración + EDA | "Usamos Amazon Reviews 2023 de Hugging Face. Descargamos en streaming dos fuentes —reseñas y catálogo— de 3 categorías: {miles(r['n_resenas_total'])} reseñas y {miles(r['n_productos'])} productos, unidas por parent_asin. El EDA muestra un fuerte desbalance: ~75 % positivas y solo ~8 % neutras; las negativas son más largas." |
| 1:15–1:50 | Notebook: Paso 2 | "Limpiamos vacíos, duplicados y HTML; normalizamos el texto conservando negaciones y signos de exclamación; creamos 15 variables de reseña y catálogo; imputamos precio con la mediana de train y excluimos average_rating para evitar fuga. Muestra estratificada de {miles(r['n_modelado'])} y split 70/10/20." |
| 1:50–2:40 | Notebook: Paso 3 | "Tres modelos: (1) Regresión Logística sobre TF-IDF de uni y bigramas, la línea base interpretable; (2) LightGBM, un ensamble de boosting que combina el texto con las variables del catálogo; (3) una red neuronal BiGRU en PyTorch que lee la reseña como secuencia, con embeddings, GRU bidireccional y pooling. Todos con pesos de clase y ajuste en validación." |
| 2:40–3:25 | App → pestaña Comparativa | "En test: Regresión Logística F1-macro {comp[LR]['F1-macro']:.3f}, LightGBM {comp[LG]['F1-macro']:.3f} y BiGRU {comp[NN]['F1-macro']:.3f}. El mejor es {MEJOR}. Para negocio lo clave es el recall de la clase negativa: {comp[LR]['Recall negativo']:.0%}, {comp[LG]['Recall negativo']:.0%} y {comp[NN]['Recall negativo']:.0%}. La clase neutra es la más difícil porque mezcla elogios y quejas." |
| 3:25–4:15 | App → Simulador y Lote | Escribir en vivo una reseña negativa y una ambigua ("Not bad at all…"), mostrar las 3 predicciones, probabilidades y la acción sugerida. Luego pestaña Lote: cargar las 300 reseñas de ejemplo y descargar el CSV. |
| 4:15–4:45 | Póster (conclusiones) | "Conclusión: el texto concentra la señal; un modelo lineal bien regularizado es muy competitivo y barato, mientras la red neuronal capta matices de orden. Trabajo futuro: Transformers y más categorías. Gracias." |
"""
open(os.path.join(BASE, "reports", "Guion_Video_Sustentacion.md"), "w", encoding="utf-8").write(guion)
print("README.md y guion generados.")
