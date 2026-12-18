"""Genera el póster infográfico académico (PDF) a partir de metricas.json,
las figuras del notebook y las capturas de la app.

Uso: python src/generar_poster.py  [editar ENLACES e INTEGRANTES abajo antes de entregar]
"""
import json
import os

import qrcode
from reportlab.lib.colors import HexColor, white
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(BASE, "reports", "figures")
CAP = os.path.join(BASE, "reports", "capturas")

# ======================== EDITAR ANTES DE ENTREGAR ========================
INTEGRANTES = [
    "EDISON FERNANDO TORRES BASTIDAS",
    "IVISNEY BERROCAL RODRÍGUEZ",
    "MARCO ESNNEIDY COPETE BENAVIDES",
    "YENNY LILIANA LEON ZAPATA",
    "WILLIAM MORA ARIZA",
]
ENLACES = {
    "App Streamlit": "https://[tu-app].streamlit.app",
    "Repositorio GitHub": "https://github.com/[usuario]/aca1-amazon-reviews",
    "Video YouTube": "https://youtu.be/[id-video]",
}
# ==========================================================================

AZUL, AZUL2, GRIS, TXT = HexColor("#1e3a8a"), HexColor("#2563eb"), HexColor("#f1f5f9"), HexColor("#1f2937")
ROJO, AMBAR, CELESTE = HexColor("#d1495b"), HexColor("#edae49"), HexColor("#2e86ab")
W, H = 60 * cm, 90 * cm
M = 1.6 * cm
COLW = (W - 2 * M - 2 * 1.0 * cm) / 3

met = json.load(open(os.path.join(BASE, "models", "metricas.json"), encoding="utf-8"))
comp = {d["Modelo"]: d for d in met["comparativa"]}
res = met["resumen"]
MEJOR = met["mejor_modelo"]

st_body = ParagraphStyle("b", fontName="Helvetica", fontSize=15, leading=20, textColor=TXT)
st_small = ParagraphStyle("s", parent=st_body, fontSize=12.5, leading=16.5)


def seccion(c, x, y, w, titulo, color=AZUL2):
    c.setFillColor(GRIS); c.rect(x, y - 1.25 * cm, w, 1.25 * cm, stroke=0, fill=1)
    c.setFillColor(color); c.rect(x, y - 1.25 * cm, 0.35 * cm, 1.25 * cm, stroke=0, fill=1)
    c.setFillColor(AZUL); c.setFont("Helvetica-Bold", 21); c.drawString(x + 0.7 * cm, y - 0.88 * cm, titulo)
    return y - 1.7 * cm


def parrafo(c, x, y, w, html, estilo=st_body):
    p = Paragraph(html, estilo); _, h = p.wrap(w, 100 * cm); p.drawOn(c, x, y - h)
    return y - h - 0.4 * cm


def imagen(c, ruta, x, y, w, max_h=None):
    if not os.path.exists(ruta):
        c.setStrokeColor(HexColor("#94a3b8")); c.setDash(4, 4); h = max_h or 8 * cm
        c.rect(x, y - h, w, h); c.setDash()
        c.setFont("Helvetica-Oblique", 13); c.setFillColor(HexColor("#64748b"))
        c.drawCentredString(x + w / 2, y - h / 2, f"[{os.path.basename(ruta)}]")
        return y - h - 0.5 * cm
    img = ImageReader(ruta); iw, ih = img.getSize(); h = w * ih / iw
    if max_h and h > max_h:
        h = max_h; w2 = h * iw / ih; x += (w - w2) / 2; w = w2
    c.drawImage(img, x, y - h, w, h, mask="auto")
    return y - h - 0.5 * cm


def caja_flujo(c, x, y, w, h, titulo, sub, color):
    c.setFillColor(color); c.roundRect(x, y - h, w, h, 0.3 * cm, stroke=0, fill=1)
    c.setFillColor(white); c.setFont("Helvetica-Bold", 13.5); c.drawCentredString(x + w / 2, y - 0.75 * cm, titulo)
    c.setFont("Helvetica", 11)
    for i, linea in enumerate(sub.split("\n")):
        c.drawCentredString(x + w / 2, y - 1.35 * cm - i * 0.48 * cm, linea)


def flecha(c, x1, y1, x2, y2):
    c.setStrokeColor(HexColor("#64748b")); c.setLineWidth(2.2); c.line(x1, y1, x2, y2)
    c.setFillColor(HexColor("#64748b"))
    p = c.beginPath(); p.moveTo(x2, y2); p.lineTo(x2 - 0.3 * cm, y2 + 0.2 * cm); p.lineTo(x2 - 0.3 * cm, y2 - 0.2 * cm); p.close()
    c.drawPath(p, stroke=0, fill=1)


c = canvas.Canvas(os.path.join(BASE, "reports", "Poster_ACA1_AmazonReviews.pdf"), pagesize=(W, H))
c.setTitle("Póster ACA 1 - Sentimiento en Amazon Reviews 2023")

# ---------------- Encabezado
c.setFillColor(AZUL); c.rect(0, H - 9.9 * cm, W, 9.9 * cm, stroke=0, fill=1)
c.setFillColor(AZUL2); c.rect(0, H - 10.3 * cm, W, 0.4 * cm, stroke=0, fill=1)
c.setFillColor(white)
c.setFont("Helvetica-Bold", 23); c.drawCentredString(W / 2, H - 1.9 * cm, "PROYECTO INTEGRADOR · ACA N° 1 · APRENDIZAJE AUTOMÁTICO & REDES NEURONALES")
c.setFont("Helvetica-Bold", 44); c.drawCentredString(W / 2, H - 4.0 * cm, "¿Cliente feliz o cliente en riesgo?")
c.setFont("Helvetica", 25); c.drawCentredString(W / 2, H - 5.4 * cm,
    "Clasificación de sentimiento en reseñas masivas de Amazon con 3 modelos de ML y despliegue en Streamlit")
c.setFont("Helvetica-Bold", 18)
c.drawCentredString(W / 2, H - 6.6 * cm, "Integrantes: " + " · ".join(INTEGRANTES[:3]))
c.drawCentredString(W / 2, H - 7.5 * cm, " · ".join(INTEGRANTES[3:]))
c.setFont("Helvetica", 15); c.drawCentredString(W / 2, H - 8.9 * cm,
    "Corporación Unificada Nacional de Educación Superior (CUN) · Especialización en Inteligencia Artificial · "
    "Docente: Hamilton Rivera Flor · Tema 1: E-Commerce & NLP")

top = H - 11.3 * cm
xs = [M + i * (COLW + 1.0 * cm) for i in range(3)]

# ================= COLUMNA 1
x, y = xs[0], top
y = seccion(c, x, y, COLW, "Objetivo")
y = parrafo(c, x, y, COLW,
    "Construir una solución integral de Machine Learning que <b>infiera el sentimiento</b> (negativo, neutro, positivo) "
    "de una reseña a partir de su <b>texto</b> y del <b>contexto del producto</b>, comparando un modelo lineal, un "
    "ensamble y una red neuronal, y desplegando el resultado en una app interactiva.")
y = seccion(c, x, y, COLW, "Situación problema")
y = parrafo(c, x, y, COLW,
    "Un marketplace recibe miles de opiniones al día; leerlas manualmente es inviable y en muchos canales (chat, "
    "redes, encuestas) <b>no hay estrellas</b>. ¿Cómo detectar a tiempo a los <b>clientes insatisfechos</b> y los "
    "<b>productos con problemas</b> para priorizar la atención y proteger la reputación de la tienda?")
y = seccion(c, x, y, COLW, "Arquitectura de datos")
y = parrafo(c, x, y, COLW,
    f"<b>Amazon Reviews 2023</b> (McAuley Lab, Hugging Face, +570 M reseñas). Se integran <b>2 fuentes</b> de "
    f"3 categorías (All_Beauty, Health &amp; Personal Care, Digital Music): <b>{res['n_resenas_total']:,}</b> reseñas "
    f"+ <b>{res['n_productos']:,}</b> productos del catálogo, unidos por <i>parent_asin</i>.".replace(",", "."), st_body)
bw, bh = (COLW - 0.8 * cm) / 2, 2.6 * cm
caja_flujo(c, x, y, bw, bh, "Reseñas (JSONL)", "rating, título, texto,\nvotos, verificada, fecha", CELESTE)
caja_flujo(c, x + bw + 0.8 * cm, y, bw, bh, "Catálogo (meta)", "precio, nº ratings,\ntienda, características", CELESTE)
y2 = y - bh - 0.9 * cm
flecha(c, x + bw / 2, y - bh, x + COLW / 2 - 0.2 * cm, y2 + 0.05 * cm)
flecha(c, x + 1.5 * bw + 0.8 * cm, y - bh, x + COLW / 2 + 0.2 * cm, y2 + 0.05 * cm)
caja_flujo(c, x, y2, COLW, bh, "Integración + limpieza (Python / Parquet)",
           "join parent_asin · sin vacíos ni duplicados · HTML/URLs\nmuestra estratificada 200k · split 70/10/20", AZUL2)
y = y2 - bh - 0.6 * cm
y = parrafo(c, x, y, COLW,
    "<b>Ingeniería de características:</b> texto normalizado (TF-IDF uni+bigramas / secuencias de tokens) + 15 "
    "variables: longitud, ¡! y ¿?, mayúsculas, votos útiles, compra verificada, imágenes, precio (imputado con mediana "
    "de train + indicador), popularidad del producto y categoría. Se excluye <i>average_rating</i> para evitar fuga del objetivo.",
    st_small)
y = imagen(c, os.path.join(FIG, "eda_distribucion.png"), x, y, COLW)
y = parrafo(c, x, y, COLW,
    "<b>EDA:</b> ~75 % de reseñas son positivas y ~8 % neutras (desbalance → pesos de clase y F1-macro). Las reseñas "
    "negativas son más largas y usan términos como <i>refund, waste, returned</i>.", st_small)
y = imagen(c, os.path.join(FIG, "eda_palabras.png"), x, y, COLW)
y = imagen(c, os.path.join(FIG, "eda_texto_tiempo.png"), x, y, COLW)
y = imagen(c, os.path.join(FIG, "eda_catalogo.png"), x, y, COLW)
y = parrafo(c, x, y, COLW,
    "El precio está disponible solo para ~33 % de las reseñas (se imputa con la mediana de train y se marca con un "
    "indicador). Tras la limpieza se eliminaron 14.077 duplicados/vacíos.", st_small)

# ================= COLUMNA 2
x, y = xs[1], top
y = seccion(c, x, y, COLW, "Flujo metodológico")
pasos = [("1 · EDA", "integración\nexploración"), ("2 · Datos", "limpieza\nfeatures"), ("3 · Modelos", "LR · LGBM\nBiGRU"),
         ("4 · Métricas", "test 20 %\nF1-macro"), ("5 · App", "Streamlit\nsimulación")]
pw = (COLW - 4 * 0.45 * cm) / 5
cols_p = [HexColor("#1e3a8a"), HexColor("#1d4ed8"), HexColor("#2563eb"), HexColor("#3b82f6"), HexColor("#0284c7")]
for i, (t, s) in enumerate(pasos):
    px_ = x + i * (pw + 0.45 * cm)
    caja_flujo(c, px_, y, pw, 2.5 * cm, t, s, cols_p[i])
    if i < 4:
        flecha(c, px_ + pw + 0.02 * cm, y - 1.25 * cm, px_ + pw + 0.43 * cm, y - 1.25 * cm)
y -= 3.2 * cm
y = seccion(c, x, y, COLW, "Los 3 modelos de Machine Learning")
modelos_txt = [
    (CELESTE, "M1 · Regresión Logística multinomial (clásico lineal)",
     f"TF-IDF de uni+bigramas (150k términos, sublinear), pesos de clase balanceados, C={res['best_C']} elegido en "
     "validación. Rápido e interpretable: cada palabra tiene un peso por clase."),
    (AMBAR, "M2 · LightGBM (ensamble de Gradient Boosting)",
     f"TF-IDF compacto (20k) + 15 variables de reseña y catálogo. Captura interacciones no lineales; early stopping "
     f"({res['best_iter_lgbm']} árboles), submuestreo de filas/columnas y pesos de clase."),
    (ROJO, "M3 · BiGRU — red neuronal recurrente (PyTorch)",
     "Tokens (160) → Embedding 96 → BiGRU 2×96 → mean+max pooling + 15 variables → Dense 128 (ReLU, dropout) → "
     "softmax 3. Lee el texto como secuencia (orden, negaciones). AdamW, CE ponderada, early stopping."),
]
for col, t, d in modelos_txt:
    c.setFillColor(col); c.rect(x, y - 0.75 * cm, 0.5 * cm, 0.75 * cm, stroke=0, fill=1)
    c.setFillColor(AZUL); c.setFont("Helvetica-Bold", 16); c.drawString(x + 0.8 * cm, y - 0.6 * cm, t)
    y = parrafo(c, x + 0.8 * cm, y - 1.0 * cm, COLW - 0.8 * cm, d, st_small)
y = seccion(c, x, y - 0.2 * cm, COLW, "Comparativa en test (no visto)")
claves = ["Accuracy", "F1-macro", "F1-ponderado", "Recall negativo", "Recall neutro", "ROC-AUC (OvR)",
          "Entrenamiento (s)", "Latencia (ms/reseña)"]
nombres = list(comp)
filas = [["Métrica", "Reg. Logística", "LightGBM", "BiGRU"]]
for k in claves:
    vals = [comp[n][k] for n in nombres]
    fmt = "{:.1f}" if "(s)" in k else ("{:.3f}" if "ms" in k else "{:.3f}")
    filas.append([k] + [fmt.format(v) for v in vals])
tabla = Table(filas, colWidths=[COLW * 0.34] + [COLW * 0.22] * 3, rowHeights=0.95 * cm)
estilo = [("BACKGROUND", (0, 0), (-1, 0), AZUL), ("TEXTCOLOR", (0, 0), (-1, 0), white),
          ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 13.5),
          ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, GRIS]),
          ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#cbd5e1"))]
for i, k in enumerate(claves, start=1):
    vals = [comp[n][k] for n in nombres]
    j = (vals.index(min(vals)) if ("(s)" in k or "ms" in k) else vals.index(max(vals))) + 1
    estilo += [("BACKGROUND", (j, i), (j, i), HexColor("#cfe8f3")), ("FONTNAME", (j, i), (j, i), "Helvetica-Bold")]
tabla.setStyle(TableStyle(estilo)); _, th = tabla.wrap(COLW, 30 * cm); tabla.drawOn(c, x, y - th); y -= th + 0.6 * cm
y = imagen(c, os.path.join(FIG, "comparativa_metricas.png"), x, y, COLW)
y = imagen(c, os.path.join(FIG, "matrices_confusion.png"), x, y, COLW)
y = imagen(c, os.path.join(FIG, "curvas_roc.png"), x, y, COLW)
xa = x; yb = imagen(c, os.path.join(FIG, "f1_por_categoria.png"), xa, y, COLW * 0.49)
imagen(c, os.path.join(FIG, "m3_curvas.png"), xa + COLW * 0.51, y, COLW * 0.49)
y = yb
y = parrafo(c, x, y, COLW,
    "<b>Lectura:</b> la BiGRU domina en F1-macro, ROC-AUC y en la clase neutra; LightGBM en accuracy y recall de "
    "negativos; la Regresión Logística es casi igual de buena entrenando ~200× más rápido. Digital Music es la "
    "categoría más difícil.", st_small)

# ================= COLUMNA 3
x, y = xs[2], top
y = seccion(c, x, y, COLW, "App interactiva en Streamlit")
y = parrafo(c, x, y, COLW,
    "Simulador en tiempo real con los 3 modelos (probabilidades y acción sugerida), análisis por lote desde CSV con "
    "descarga de resultados, comparativa interactiva de métricas y EDA.", st_small)
y = imagen(c, os.path.join(CAP, "app_simulador.png"), x, y, COLW, max_h=15 * cm)
y = imagen(c, os.path.join(CAP, "app_comparativa.png"), x, y, COLW, max_h=13 * cm)
y = imagen(c, os.path.join(CAP, "app_lote.png"), x, y, COLW, max_h=13 * cm)
y = imagen(c, os.path.join(FIG, "m2_importancia.png"), x + COLW * 0.15, y, COLW * 0.7)
y = seccion(c, x, y, COLW, "Conclusiones")
f1 = {n: comp[n]["F1-macro"] for n in nombres}
rn = {n: comp[n]["Recall negativo"] for n in nombres}
orden = sorted(f1, key=f1.get, reverse=True)
y = parrafo(c, x, y, COLW,
    f"• <b>{MEJOR}</b> obtuvo el mejor F1-macro (<b>{f1[MEJOR]:.3f}</b>), frente a {orden[1]} ({f1[orden[1]]:.3f}) y "
    f"{orden[2]} ({f1[orden[2]]:.3f}); todos muy por encima del azar (0,33).<br/>"
    f"• Detección de clientes insatisfechos (recall negativo): LR {rn[nombres[0]]:.1%}, LightGBM {rn[nombres[1]]:.1%}, "
    f"BiGRU {rn[nombres[2]]:.1%} → se pueden escalar a servicio al cliente de forma automática.<br/>"
    "• La clase <b>neutra</b> es la más difícil: las reseñas de 3 estrellas mezclan elogios y quejas.<br/>"
    "• Trade-off de negocio: la Regresión Logística es la más barata y explicable; la BiGRU capta matices del orden "
    "(negaciones) a mayor costo; LightGBM combina texto y variables numéricas.<br/>"
    "• Recomendación: BiGRU para el análisis fino y Regresión Logística como filtro en tiempo real de alto volumen.<br/>"
    "• Trabajo futuro: Transformers (DistilBERT), más categorías y regresión ordinal de estrellas.", st_small)
y = seccion(c, x, y, COLW, "Enlaces públicos")
qs = 4.6 * cm
gap = (COLW - 3 * qs) / 2
for i, (nombre, url) in enumerate(ENLACES.items()):
    ruta = os.path.join(BASE, "reports", f"qr_{i}.png")
    qrcode.make(url).save(ruta)
    qx = x + i * (qs + gap)
    c.drawImage(ruta, qx, y - qs, qs, qs)
    c.setFillColor(AZUL); c.setFont("Helvetica-Bold", 13); c.drawCentredString(qx + qs / 2, y - qs - 0.55 * cm, nombre)
y -= qs + 1.0 * cm
for nombre, url in ENLACES.items():
    c.setFillColor(TXT); c.setFont("Helvetica", 12.5); c.drawString(x, y, f"{nombre}: ")
    c.setFillColor(AZUL2); c.drawString(x + 4.6 * cm, y, url); c.linkURL(url, (x + 4.6 * cm, y - 0.15 * cm, x + COLW, y + 0.45 * cm))
    y -= 0.7 * cm
y -= 0.3 * cm
y = parrafo(c, x, y, COLW,
    "<b>Referencia:</b> Hou, Y., Li, J., He, Z., Yan, A., Chen, X., &amp; McAuley, J. (2024). <i>Bridging language "
    "and items for retrieval and recommendation</i>. Amazon Reviews 2023 [Conjunto de datos]. Hugging Face.",
    ParagraphStyle("r", parent=st_small, fontSize=11, leading=14))

c.setFillColor(AZUL); c.rect(0, 0, W, 1.3 * cm, stroke=0, fill=1)
c.setFillColor(white); c.setFont("Helvetica", 12)
c.drawCentredString(W / 2, 0.45 * cm, "Reproducible: notebook ACA1_AmazonReviews_ML.ipynb · app.py · requirements.txt · "
                    "Python 3.12 · scikit-learn · LightGBM · PyTorch · Streamlit")
c.showPage(); c.save()
print("Póster generado: reports/Poster_ACA1_AmazonReviews.pdf")
