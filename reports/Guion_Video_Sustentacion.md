# Guion — Video de sustentación (objetivo: 4 min 30 s)

> Consejo: grabar pantalla con OBS o la grabadora de Windows (Win+Alt+R), cámara en esquina. Publicar en YouTube
> (público o no listado) y pegar el enlace en `src/generar_poster.py` (ENLACES) antes de regenerar el póster.

| Tiempo | Pantalla | Qué decir |
|---|---|---|
| 0:00–0:30 | Póster (encabezado) | Presentación del equipo. "Un marketplace recibe miles de reseñas al día; en muchos canales no hay estrellas. Nuestra pregunta: ¿podemos detectar automáticamente si un cliente está satisfecho, neutral o insatisfecho para actuar a tiempo?" |
| 0:30–1:15 | Notebook: integración + EDA | "Usamos Amazon Reviews 2023 de Hugging Face. Descargamos en streaming dos fuentes —reseñas y catálogo— de 3 categorías: 1.326.083 reseñas y 243.420 productos, unidas por parent_asin. El EDA muestra un fuerte desbalance: ~75 % positivas y solo ~8 % neutras; las negativas son más largas." |
| 1:15–1:50 | Notebook: Paso 2 | "Limpiamos vacíos, duplicados y HTML; normalizamos el texto conservando negaciones y signos de exclamación; creamos 15 variables de reseña y catálogo; imputamos precio con la mediana de train y excluimos average_rating para evitar fuga. Muestra estratificada de 199.889 y split 70/10/20." |
| 1:50–2:40 | Notebook: Paso 3 | "Tres modelos: (1) Regresión Logística sobre TF-IDF de uni y bigramas, la línea base interpretable; (2) LightGBM, un ensamble de boosting que combina el texto con las variables del catálogo; (3) una red neuronal BiGRU en PyTorch que lee la reseña como secuencia, con embeddings, GRU bidireccional y pooling. Todos con pesos de clase y ajuste en validación." |
| 2:40–3:25 | App → pestaña Comparativa | "En test: Regresión Logística F1-macro 0.743, LightGBM 0.743 y BiGRU 0.752. El mejor es BiGRU (red neuronal). Para negocio lo clave es el recall de la clase negativa: 83%, 84% y 79%. La clase neutra es la más difícil porque mezcla elogios y quejas." |
| 3:25–4:15 | App → Simulador y Lote | Escribir en vivo una reseña negativa y una ambigua ("Not bad at all…"), mostrar las 3 predicciones, probabilidades y la acción sugerida. Luego pestaña Lote: cargar las 300 reseñas de ejemplo y descargar el CSV. |
| 4:15–4:45 | Póster (conclusiones) | "Conclusión: el texto concentra la señal; un modelo lineal bien regularizado es muy competitivo y barato, mientras la red neuronal capta matices de orden. Trabajo futuro: Transformers y más categorías. Gracias." |
