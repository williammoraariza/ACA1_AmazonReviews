"""App Streamlit — Clasificación de sentimiento en reseñas de Amazon (ACA 1, CUN).
Ejecutar:  streamlit run app.py
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from scipy import sparse

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE, "src"))
from modelo_rnn import BiGRUSentimiento, Vocabulario, predecir_proba  # noqa: E402
from preprocesamiento import (CATEGORIAS, ETIQUETAS, features_numericas,  # noqa: E402
                              limpiar_texto, texto_crudo)

st.set_page_config(page_title="Sentimiento de reseñas · Amazon 2023", page_icon="🛒", layout="wide")
COLORES = {"negativo": "#d1495b", "neutro": "#edae49", "positivo": "#2e86ab"}
EMOJI = {"negativo": "😠", "neutro": "😐", "positivo": "😀"}
NOMBRES = ["Regresión Logística", "LightGBM", "BiGRU (red neuronal)"]


@st.cache_resource(show_spinner="Cargando modelos…")
def cargar_modelos():
    m1 = joblib.load(os.path.join(BASE, "models", "m1_logreg.joblib"))
    m2 = joblib.load(os.path.join(BASE, "models", "m2_lightgbm.joblib"))
    ck = torch.load(os.path.join(BASE, "models", "m3_bigru.pt"), weights_only=False)
    vocab = Vocabulario(max_len=ck["max_len"]); vocab.stoi = ck["vocab_stoi"]
    red = BiGRUSentimiento(len(vocab), ck["emb_dim"], ck["hidden"], ck["n_num"])
    red.load_state_dict(ck["estado"]); red.eval()
    return m1, m2, {"red": red, "vocab": vocab, "scaler": ck["scaler"], "price_median": ck["price_median"]}


@st.cache_data
def cargar_metricas():
    with open(os.path.join(BASE, "models", "metricas.json"), encoding="utf-8") as f:
        return json.load(f)


def preparar(df):
    """df con columnas: categoria, title, text, helpful_vote, verified_purchase, n_images,
    price, rating_number, n_features (las faltantes se completan con valores neutros)."""
    df = df.copy()
    for c, v in {"title": "", "text": "", "helpful_vote": 0, "verified_purchase": True, "n_images": 0,
                 "price": np.nan, "rating_number": 0, "n_features": 0, "categoria": "All_Beauty"}.items():
        if c not in df:
            df[c] = v
    df["texto"] = [texto_crudo(a, b) for a, b in zip(df["title"].fillna(""), df["text"].fillna(""))]
    df["texto_limpio"] = df["texto"].map(limpiar_texto)
    return df


def predecir(df, m1, m2, m3):
    df = preparar(df)
    F = features_numericas(df, m2["price_median"])
    P1 = m1.predict_proba(df["texto_limpio"])
    X2 = sparse.hstack([m2["tfidf"].transform(df["texto_limpio"]), sparse.csr_matrix(F.values)]).tocsr().astype(np.float32)
    P2 = m2["modelo"].predict_proba(X2)
    S = m3["vocab"].codificar(df["texto_limpio"].tolist())
    N = m3["scaler"].transform(F.values).astype(np.float32)
    P3 = predecir_proba(m3["red"], S, N)
    return dict(zip(NOMBRES, [P1, P2, P3]))


m1, m2, m3 = cargar_modelos()
MET = cargar_metricas()
comp = pd.DataFrame(MET["comparativa"]).set_index("Modelo")

# ---------------------------------------------------------------- Encabezado
st.title("🛒 Analizador de sentimiento de reseñas — Amazon Reviews 2023")
st.caption("ACA 1 · Aprendizaje Automático · Especialización en IA (CUN) · "
           "3 modelos comparados: Regresión Logística, LightGBM y BiGRU (PyTorch)")
st.caption("Integrantes: Edison Fernando Torres Bastidas · Ivisney Berrocal Rodríguez · "
           "Marco Esnneidy Copete Benavides · Yenny Liliana Leon Zapata · William Mora Ariza")
r = MET["resumen"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Reseñas integradas", f"{r['n_resenas_total']:,}")
c2.metric("Productos en catálogo", f"{r['n_productos']:,}")
c3.metric("Muestra de modelado", f"{r['n_modelado']:,}")
c4.metric("Mejor modelo (F1-macro)", MET["mejor_modelo"].split(" (")[0],f"{comp.loc[MET['mejor_modelo'], 'F1-macro']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Simulador", "📦 Análisis por lote", "📊 Comparativa de modelos", "🔎 Datos y EDA"])

# ---------------------------------------------------------------- Simulador
with tab1:
    EJEMPLOS = {
        "— escribir mi propia reseña —": ("", ""),
        "Positiva": ("Absolutely love it!", "This shampoo leaves my hair soft and shiny. Smells amazing and a little goes a long way. Will buy again."),
        "Negativa": ("Waste of money", "Broke after two days and the seller never answered. I returned it and I'm still waiting for my refund."),
        "Neutra / mixta": ("It's okay", "The sound quality is fine but the packaging was damaged and it took longer than expected. Not bad, not great."),
        "Sarcasmo / negación": ("Not bad at all", "I was expecting it to be terrible, but honestly it isn't bad. Not my favorite, though."),
    }
    izq, der = st.columns([1.1, 1])
    with izq:
        ej = st.selectbox("Cargar un ejemplo", list(EJEMPLOS), index=2)
        titulo = st.text_input("Título de la reseña", EJEMPLOS[ej][0])
        texto = st.text_area("Texto de la reseña (inglés)", EJEMPLOS[ej][1], height=150)
        with st.expander("Contexto del producto y de la reseña (usado por LightGBM y BiGRU)", expanded=False):
            a, b = st.columns(2)
            categoria = a.selectbox("Categoría", CATEGORIAS)
            precio = a.number_input("Precio (USD, 0 = desconocido)", 0.0, 2000.0, 15.0)
            n_ratings = a.number_input("Nº de ratings del producto", 0, 500_000, 120)
            n_feat = b.slider("Nº de características en la ficha", 0, 15, 4)
            votos = b.number_input("Votos 'útil'", 0, 5000, 0)
            verif = b.checkbox("Compra verificada", True)
            imgs = b.slider("Imágenes adjuntas", 0, 10, 0)
    with der:
        if (titulo + texto).strip():
            fila = pd.DataFrame([{"categoria": categoria, "title": titulo, "text": texto, "helpful_vote": votos,
                                  "verified_purchase": verif, "n_images": imgs,
                                  "price": precio if precio > 0 else np.nan, "rating_number": n_ratings,
                                  "n_features": n_feat}])
            P = predecir(fila, m1, m2, m3)
            cols = st.columns(3)
            for col, (nombre, p) in zip(cols, P.items()):
                e = ETIQUETAS[int(p[0].argmax())]
                col.markdown(f"**{nombre}**")
                col.markdown(f"<div style='font-size:2.2rem'>{EMOJI[e]}</div>"
                             f"<b style='color:{COLORES[e]};font-size:1.2rem'>{e.upper()}</b><br>"
                             f"confianza {p[0].max():.1%}", unsafe_allow_html=True)
            prob = pd.DataFrame({n: p[0] for n, p in P.items()}, index=ETIQUETAS).T.reset_index(names="Modelo")
            fig = px.bar(prob.melt(id_vars="Modelo", var_name="Sentimiento", value_name="Probabilidad"),
                         x="Probabilidad", y="Modelo", color="Sentimiento", orientation="h",
                         color_discrete_map=COLORES, range_x=[0, 1], height=260)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig, use_container_width=True)
            votos_m = [ETIQUETAS[int(p[0].argmax())] for p in P.values()]
            consenso = max(set(votos_m), key=votos_m.count)
            if consenso == "negativo":
                st.error("🚨 Acción sugerida: escalar a servicio al cliente (cliente insatisfecho).")
            elif consenso == "neutro":
                st.warning("🔍 Acción sugerida: revisar — opinión mixta, posible oportunidad de mejora.")
            else:
                st.success("✅ Cliente satisfecho: candidato a testimonio / programa de fidelización.")
        else:
            st.info("Escribe o elige una reseña para ver la predicción en tiempo real.")

# ---------------------------------------------------------------- Lote
with tab2:
    st.write("Sube un CSV con al menos la columna **text** (opcionales: title, categoria, price, rating_number, "
             "helpful_vote, verified_purchase, n_images, n_features). Si no tienes uno, usa la muestra de test.")
    archivo = st.file_uploader("CSV de reseñas", type="csv")
    usar_demo = st.checkbox("Usar 300 reseñas de ejemplo del conjunto de test", value=archivo is None)
    df_lote = pd.read_csv(archivo) if archivo is not None else (
        pd.read_csv(os.path.join(BASE, "data", "ejemplos_test.csv")) if usar_demo else None)
    if df_lote is not None and len(df_lote):
        modelo_sel = st.radio("Modelo", NOMBRES, horizontal=True, index=NOMBRES.index(MET["mejor_modelo"]))
        P = predecir(df_lote, m1, m2, m3)[modelo_sel]
        df_lote["prediccion"] = [ETIQUETAS[i] for i in P.argmax(1)]
        df_lote["confianza"] = P.max(1).round(3)
        k1, k2 = st.columns([1, 2])
        dist = df_lote["prediccion"].value_counts()
        k1.plotly_chart(px.pie(values=dist.values, names=dist.index, color=dist.index, color_discrete_map=COLORES,
                               hole=0.45, height=300), use_container_width=True)
        if "rating" in df_lote:
            real = df_lote["rating"].apply(lambda x: ETIQUETAS[0 if x <= 2 else (1 if x == 3 else 2)])
            k1.metric("Exactitud vs. estrellas reales", f"{(real == df_lote['prediccion']).mean():.1%}")
        k2.dataframe(df_lote[[c for c in ["categoria", "title", "text", "rating", "prediccion", "confianza"] if c in df_lote]]
                     .sort_values("confianza", ascending=False), height=320, use_container_width=True)
        st.download_button("⬇️ Descargar resultados", df_lote.to_csv(index=False).encode("utf-8"),
                           "predicciones_sentimiento.csv", "text/csv")

# ---------------------------------------------------------------- Comparativa
with tab3:
    st.subheader("Métricas en el conjunto de test")
    st.dataframe(comp.style.format("{:.4f}").highlight_max(
        subset=[c for c in comp.columns if c not in ("Entrenamiento (s)", "Latencia (ms/reseña)")], color="#cfe8f3"),
        use_container_width=True)
    met = st.multiselect("Métricas a graficar", list(comp.columns[:8]),
                         default=["Accuracy", "F1-macro", "Recall negativo", "Recall neutro", "ROC-AUC (OvR)"])
    larga = comp[met].reset_index().melt(id_vars="Modelo", var_name="Métrica", value_name="Valor")
    st.plotly_chart(px.bar(larga, x="Métrica", y="Valor", color="Modelo", barmode="group", text_auto=".3f",
                           color_discrete_sequence=["#2e86ab", "#edae49", "#d1495b"], height=380),
                    use_container_width=True)
    cols = st.columns(3)
    for col, nombre in zip(cols, NOMBRES):
        cm = np.array(MET["matrices"][nombre]); cmn = cm / cm.sum(1, keepdims=True)
        fig = go.Figure(go.Heatmap(z=cmn, x=ETIQUETAS, y=ETIQUETAS, colorscale="Blues", showscale=False,
                                   text=[[f"{v:.1%}<br>({n:,})" for v, n in zip(fr, fn)] for fr, fn in zip(cmn, cm)],
                                   texttemplate="%{text}"))
        fig.update_layout(title=nombre, xaxis_title="Predicho", yaxis_title="Real", height=330,
                          margin=dict(l=0, r=0, t=40, b=0), yaxis_autorange="reversed")
        col.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(comp.reset_index(), x="Modelo", y="Entrenamiento (s)", title="Tiempo de entrenamiento (s)",
                          color="Modelo", color_discrete_sequence=["#2e86ab", "#edae49", "#d1495b"], height=300),
                   use_container_width=True)
    b.plotly_chart(px.bar(comp.reset_index(), x="Modelo", y="Latencia (ms/reseña)", title="Latencia de inferencia (ms/reseña)",
                          color="Modelo", color_discrete_sequence=["#2e86ab", "#edae49", "#d1495b"], height=300),
                   use_container_width=True)
    pc = pd.DataFrame(MET["por_categoria"]).set_index("Categoría")
    st.plotly_chart(px.bar(pc.reset_index().melt(id_vars="Categoría", var_name="Modelo", value_name="F1-macro"),
                           x="Categoría", y="F1-macro", color="Modelo", barmode="group", text_auto=".3f",
                           title="F1-macro por categoría", color_discrete_sequence=["#d1495b", "#edae49", "#2e86ab"],
                           height=340), use_container_width=True)

# ---------------------------------------------------------------- EDA
with tab4:
    st.subheader("Arquitectura de datos")
    st.markdown("""
    `Hugging Face (JSONL, streaming)` → **reseñas** + **catálogo (meta)** de 3 categorías → *join* por `parent_asin`
    → limpieza (vacíos, duplicados, HTML, URLs) → muestreo estratificado (200k) → split 70/10/20
    → TF-IDF / vocabulario + 15 variables numéricas → **3 modelos** → métricas → esta app.
    """)
    st.dataframe(pd.DataFrame(r["por_categoria"]), use_container_width=True)
    figs = [("eda_distribucion", "Distribución del objetivo"), ("eda_texto_tiempo", "Texto y tiempo"),
            ("eda_catalogo", "Catálogo vs. sentimiento"), ("eda_palabras", "Términos característicos"),
            ("m2_importancia", "Importancia de variables (LightGBM)"), ("m3_curvas", "Entrenamiento BiGRU")]
    for f, t in figs:
        ruta = os.path.join(BASE, "reports", "figures", f + ".png")
        if os.path.exists(ruta):
            st.markdown(f"**{t}**"); st.image(ruta, use_container_width=True)
