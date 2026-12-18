"""Genera el notebook ACA1_AmazonReviews_ML.ipynb (luego se ejecuta con nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# ACA N° 1 — Aprendizaje Automático & Redes Neuronales
## Clasificación de sentimiento en reseñas masivas de Amazon (Amazon Reviews 2023)

**Corporación Unificada Nacional de Educación Superior (CUN)** · Especialización en Inteligencia Artificial
Asignatura: Aprendizaje Automático · Docente: Hamilton Rivera Flor  
**Integrantes:** Edison Fernando Torres Bastidas · Ivisney Berrocal Rodríguez · Marco Esnneidy Copete Benavides · Yenny Liliana Leon Zapata · William Mora Ariza
**Tema 1: E-Commerce & NLP** — Modalidad: *clasificación de sentimiento en reseñas masivas*

### Situación problema
Un marketplace recibe miles de reseñas por día. Leerlas manualmente es imposible, y la calificación en
estrellas no siempre está disponible (chats, redes sociales, encuestas abiertas, correos de soporte).
**¿Podemos inferir automáticamente si un cliente está satisfecho, neutral o insatisfecho a partir del texto
de su opinión y del contexto del producto, para priorizar la atención de clientes insatisfechos y detectar
productos con problemas de calidad?**

### Objetivo
Integrar reseñas y catálogo de productos de **Amazon Reviews 2023** (McAuley Lab, +570M reseñas),
limpiar y preparar los datos, entrenar y comparar **3 modelos** — dos clásicos y una red neuronal — y
desplegar el mejor en una app interactiva de **Streamlit**.

| # | Modelo | Familia | Entrada |
|---|--------|---------|---------|
| M1 | Regresión Logística multinomial | Lineal clásico | TF-IDF (uni+bigramas) |
| M2 | LightGBM (Gradient Boosting) | Ensamble de árboles | TF-IDF + 15 variables numéricas (reseña + catálogo) |
| M3 | BiGRU (red recurrente bidireccional) | Deep Learning (PyTorch) | Secuencia de tokens (embeddings) + variables numéricas |

**Variable objetivo** (3 clases): `negativo` (1–2★), `neutro` (3★), `positivo` (4–5★).
**Métrica principal:** F1-macro (las clases están desbalanceadas, ~75 % positivas), con atención especial al
*recall* de la clase negativa (clientes insatisfechos que no queremos dejar pasar).
""")

code(r"""
import os, sys, time, json, warnings, random
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath("src"))
from preprocesamiento import (ETIQUETAS, CATEGORIAS, NUM_FEATURES, rating_a_sentimiento,
                              texto_crudo, limpiar_texto, features_numericas)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
os.makedirs("reports/figures", exist_ok=True); os.makedirs("models", exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
PALETA = {"negativo": "#d1495b", "neutro": "#edae49", "positivo": "#2e86ab"}
def guardar(nombre):
    plt.tight_layout(); plt.savefig(f"reports/figures/{nombre}.png", dpi=130, bbox_inches="tight"); plt.show()
print("Versiones -> pandas", pd.__version__, "| numpy", np.__version__)
""")

md(r"""
---
# PASO 1 — Exploración, integración de datos y EDA

Los datos se descargaron con `src/descargar_datos.py`, que lee en *streaming* (línea a línea) los archivos
JSONL oficiales de Hugging Face para 3 categorías: **All_Beauty**, **Health_and_Personal_Care** y
**Digital_Music**. Se obtienen dos fuentes:

* **Reseñas** (`reviews`): rating, título, texto, usuario, fecha, votos útiles, compra verificada, imágenes.
* **Catálogo** (`meta`): precio, rating promedio, número de ratings, tienda, nº de características del producto.

Ambas se integran por la llave `parent_asin` (producto padre).
""")

code(r"""
reviews = pd.read_parquet("data/reviews.parquet")
meta = pd.read_parquet("data/meta.parquet")
print(f"Reseñas: {reviews.shape}  |  Productos (catálogo): {meta.shape}")
display(reviews.head(3)); display(meta.head(3))
""")

code(r"""
# Integración multi-fuente: reseñas  ⟕  catálogo (left join por parent_asin)
df = reviews.merge(meta.drop(columns=["categoria"]), on="parent_asin", how="left", validate="many_to_one")
cobertura = df["main_category"].notna().mean() if "main_category" in df else df["rating_number"].notna().mean()
print(f"Dataset integrado: {df.shape} | reseñas con producto encontrado en catálogo: {df['rating_number'].notna().mean():.1%}")
df["fecha"] = pd.to_datetime(df["timestamp"], unit="ms")
resumen = df.groupby("categoria").agg(resenas=("rating", "size"), productos=("parent_asin", "nunique"),
                                     usuarios=("user_id", "nunique"), rating_medio=("rating", "mean"),
                                     desde=("fecha", "min"), hasta=("fecha", "max"))
resumen
""")

code(r"""
# Calidad de datos: nulos por columna (%)
nulos = (df.isna().mean() * 100).round(2).sort_values(ascending=False)
print("Porcentaje de nulos:"); display(nulos[nulos > 0].to_frame("% nulos"))
print("Textos vacíos:", (df["text"].fillna("").str.strip() == "").sum())
print("Duplicados exactos (usuario, producto, texto):", df.duplicated(["user_id", "asin", "text"]).sum())
""")

code(r"""
df["sentimiento"] = df["rating"].apply(rating_a_sentimiento).map(dict(enumerate(ETIQUETAS)))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
df["rating"].value_counts().sort_index().plot.bar(ax=ax[0], color="#2e86ab")
ax[0].set_title("Distribución de estrellas (todas las reseñas)"); ax[0].set_xlabel("rating"); ax[0].set_ylabel("reseñas")
(pd.crosstab(df["categoria"], df["sentimiento"], normalize="index")[ETIQUETAS] * 100).plot.barh(
    stacked=True, ax=ax[1], color=[PALETA[e] for e in ETIQUETAS])
ax[1].set_title("Sentimiento por categoría (%)"); ax[1].set_xlabel("%"); ax[1].legend(loc="lower right")
guardar("eda_distribucion")
print((df["sentimiento"].value_counts(normalize=True) * 100).round(1))
""")

code(r"""
df["n_palabras"] = df["text"].fillna("").str.split().str.len()
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.boxplot(data=df.sample(200_000, random_state=SEED), x="rating", y="n_palabras", ax=ax[0],
            showfliers=False, color="#9ecae1")
ax[0].set_title("Longitud del texto vs. rating")
df.set_index("fecha").resample("YE")["rating"].size().plot(ax=ax[1], color="#2e86ab")
ax[1].set_title("Volumen de reseñas por año"); ax[1].set_xlabel("")
df.groupby("verified_purchase")["rating"].mean().plot.bar(ax=ax[2], color=["#edae49", "#2e86ab"])
ax[2].set_title("Rating medio: compra verificada vs. no"); ax[2].set_ylim(3, 4.5)
guardar("eda_texto_tiempo")
""")

code(r"""
# Relación catálogo ↔ reseña: precio y popularidad del producto
tmp = df.dropna(subset=["price"]).copy()
tmp["rango_precio"] = pd.qcut(tmp["price"], 5, duplicates="drop")
tmp["popularidad"] = pd.qcut(np.log1p(tmp["rating_number"]), 5, duplicates="drop",
                             labels=["muy baja", "baja", "media", "alta", "muy alta"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
(tmp.groupby("rango_precio", observed=True)["sentimiento"].apply(lambda s: (s == "negativo").mean()) * 100).plot.bar(ax=ax[0], color="#d1495b")
ax[0].set_title("% de reseñas negativas por quintil de precio"); ax[0].set_xlabel("precio (USD)")
(tmp.groupby("popularidad", observed=True)["sentimiento"].apply(lambda s: (s == "negativo").mean()) * 100).plot.bar(ax=ax[1], color="#d1495b")
ax[1].set_title("% de reseñas negativas por popularidad del producto"); ax[1].set_xlabel("nº de ratings (quintil)")
guardar("eda_catalogo")
print(f"Reseñas con precio disponible en catálogo: {df['price'].notna().mean():.1%}")
""")

code(r"""
# Palabras más discriminativas por sentimiento (frecuencia relativa en una muestra)
from sklearn.feature_extraction.text import CountVectorizer
muestra = df.sample(60_000, random_state=SEED)
cv = CountVectorizer(stop_words="english", min_df=20, max_features=5000)
Xc = cv.fit_transform(muestra["text"].fillna("").str.lower())
voc = np.array(cv.get_feature_names_out())
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, e in zip(axes, ETIQUETAS):
    m = (muestra["sentimiento"] == e).values
    frec_e = np.asarray(Xc[m].sum(0)).ravel() / m.sum()
    frec_o = np.asarray(Xc[~m].sum(0)).ravel() / (~m).sum()
    score = np.log((frec_e + 1e-4) / (frec_o + 1e-4))
    top = np.argsort(score)[-12:]
    ax.barh(voc[top], score[top], color=PALETA[e]); ax.set_title(f"Términos característicos: {e}")
guardar("eda_palabras")
""")

md(r"""
**Hallazgos del EDA**

* Fuerte **desbalance**: ~3 de cada 4 reseñas son positivas y la clase *neutro* es la minoritaria (~8 %).
  → se usan pesos de clase y F1-macro como métrica.
* Las reseñas **negativas son más largas** (el cliente insatisfecho explica el problema) → la longitud es una
  señal útil para los modelos con variables numéricas.
* El vocabulario es muy discriminativo ("refund", "waste", "returned" vs. "love", "perfect"), lo que
  anticipa buen desempeño de modelos sobre texto; la clase *neutro* ("ok", "but", "however") es la más ambigua.
* El catálogo aporta contexto: la tasa de negativos varía según precio y popularidad del producto.
* Hay nulos en `price` (catálogo) y textos vacíos/duplicados que deben tratarse.
""")

md(r"""
---
# PASO 2 — Limpieza, preprocesamiento e ingeniería de características

1. Eliminar reseñas sin texto y duplicados exactos (mismo usuario, producto y texto).
2. Construir el texto = `título + texto`, decodificar entidades HTML y eliminar etiquetas (`<br />`).
3. Normalización para los modelos (`limpiar_texto`): minúsculas, sin URLs ni símbolos, conservando `! ?` y
   apóstrofes (negaciones como *don't* son clave para el sentimiento).
4. **Muestreo estratificado** de 200 000 reseñas (por categoría × sentimiento) para entrenar en CPU en tiempos
   razonables; el pipeline completo (descarga en streaming + parquet) escala a más categorías.
5. División estratificada **70 % train / 10 % validación / 20 % test**. Todo lo que "aprende" de los datos
   (vocabulario TF-IDF, mediana para imputar precio, escalado) se ajusta **solo con train** para evitar fuga.
6. **Variables numéricas** (15): longitud (caracteres y palabras, log), nº de `!` y `?`, proporción de
   mayúsculas, votos útiles (log), compra verificada, nº de imágenes, precio (log, imputado con la mediana de
   train + indicador de faltante), popularidad del producto (log nº de ratings), nº de características del
   producto y categoría (one-hot).
   > Se excluye deliberadamente `average_rating` del catálogo porque incluye la propia calificación de la reseña
   > (fuga de información del objetivo).
""")

code(r"""
n0 = len(df)
df["text"] = df["text"].fillna(""); df["title"] = df["title"].fillna("")
df = df[(df["text"].str.strip() != "") | (df["title"].str.strip() != "")]
df = df.drop_duplicates(["user_id", "asin", "text"])
print(f"Registros: {n0:,} -> {len(df):,} tras quitar vacíos y duplicados ({n0-len(df):,} eliminados)")

N = int(os.environ.get("ACA_N", 200_000))   # tamaño de la muestra de modelado
df["estrato"] = df["categoria"] + "_" + df["sentimiento"]
data = df.groupby("estrato").sample(frac=N / len(df), random_state=SEED).reset_index(drop=True)
data["texto"] = [texto_crudo(a, b) for a, b in zip(data["title"], data["text"])]
data["texto_limpio"] = data["texto"].map(limpiar_texto)
data["y"] = data["rating"].apply(rating_a_sentimiento)
data = data[data["texto_limpio"].str.len() > 0].reset_index(drop=True)
print("Muestra de modelado:", data.shape)
print(data["sentimiento"].value_counts(normalize=True).round(3))
data[["texto", "texto_limpio", "rating", "sentimiento"]].head()
""")

code(r"""
from sklearn.model_selection import train_test_split
idx_train, idx_test = train_test_split(data.index, test_size=0.20, stratify=data["estrato"], random_state=SEED)
idx_train, idx_val = train_test_split(idx_train, test_size=0.125, stratify=data.loc[idx_train, "estrato"], random_state=SEED)
tr, va, te = data.loc[idx_train], data.loc[idx_val], data.loc[idx_test]
y_tr, y_va, y_te = tr["y"].values, va["y"].values, te["y"].values
print(f"train={len(tr):,}  val={len(va):,}  test={len(te):,}")

PRICE_MEDIAN = float(tr["price"].median())            # imputación con estadístico de TRAIN
F_tr, F_va, F_te = (features_numericas(d, PRICE_MEDIAN) for d in (tr, va, te))
print("Mediana de precio (train):", PRICE_MEDIAN)
F_tr.describe().T.round(3)
""")

code(r"""
from sklearn.utils.class_weight import compute_class_weight
PESOS = compute_class_weight("balanced", classes=np.arange(3), y=y_tr)
print("Pesos de clase (balanced):", dict(zip(ETIQUETAS, PESOS.round(3))))
""")

md(r"""
---
# PASO 3 — Modelado: 3 algoritmos

### M1 · Regresión Logística multinomial + TF-IDF (línea base clásica)
*Justificación:* modelo lineal, rápido, interpretable (cada palabra tiene un peso por clase) y muy fuerte en
texto de alta dimensionalidad y disperso. Se usa TF-IDF de uni+bigramas (captura "not good", "waste money") con
`sublinear_tf`, y se ajusta la regularización `C` con el conjunto de validación.
""")

code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=150_000, sublinear_tf=True)
Xt_tr = tfidf.fit_transform(tr["texto_limpio"]); Xt_va = tfidf.transform(va["texto_limpio"]); Xt_te = tfidf.transform(te["texto_limpio"])
print("Matriz TF-IDF train:", Xt_tr.shape)

resultados_c = {}
for Cval in [0.5, 1, 2, 4, 8]:
    lr = LogisticRegression(C=Cval, max_iter=2000, class_weight="balanced", solver="saga")
    lr.fit(Xt_tr, y_tr)
    resultados_c[Cval] = f1_score(y_va, lr.predict(Xt_va), average="macro")
    print(f"C={Cval:<4} F1-macro(val)={resultados_c[Cval]:.4f}")
BEST_C = max(resultados_c, key=resultados_c.get)

t0 = time.time()
m1 = LogisticRegression(C=BEST_C, max_iter=2000, class_weight="balanced", solver="saga").fit(Xt_tr, y_tr)
T_TRAIN = {"Regresión Logística": time.time() - t0}
modelo1 = Pipeline([("tfidf", tfidf), ("clf", m1)])
print(f"Mejor C={BEST_C} | tiempo de entrenamiento: {T_TRAIN['Regresión Logística']:.1f}s")
""")

code(r"""
# Interpretabilidad: términos con mayor peso por clase
voc = np.array(tfidf.get_feature_names_out())
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for k, ax in enumerate(axes):
    top = np.argsort(m1.coef_[k])[-12:]
    ax.barh(voc[top], m1.coef_[k][top], color=PALETA[ETIQUETAS[k]]); ax.set_title(f"Mayor peso → {ETIQUETAS[k]}")
guardar("m1_coeficientes")
""")

md(r"""
### M2 · LightGBM (ensamble de Gradient Boosting) sobre TF-IDF + variables de reseña y catálogo
*Justificación:* los ensambles de árboles capturan interacciones no lineales (p. ej. texto largo + muchos `!`
+ producto poco popular) y combinan de forma natural el texto con las variables numéricas del catálogo
(integración multi-fuente). Se usa un TF-IDF más compacto (20 000 términos) para eficiencia, pesos de clase y
*early stopping* sobre validación para evitar sobreajuste.
""")

code(r"""
import lightgbm as lgb
from scipy import sparse

tfidf2 = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, max_features=20_000, sublinear_tf=True)
X2_tr = sparse.hstack([tfidf2.fit_transform(tr["texto_limpio"]), sparse.csr_matrix(F_tr.values)]).tocsr().astype(np.float32)
X2_va = sparse.hstack([tfidf2.transform(va["texto_limpio"]), sparse.csr_matrix(F_va.values)]).tocsr().astype(np.float32)
X2_te = sparse.hstack([tfidf2.transform(te["texto_limpio"]), sparse.csr_matrix(F_te.values)]).tocsr().astype(np.float32)
nombres2 = list(tfidf2.get_feature_names_out()) + NUM_FEATURES

t0 = time.time()
m2 = lgb.LGBMClassifier(objective="multiclass", n_estimators=1500, learning_rate=0.08, num_leaves=63,
                        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                        reg_lambda=1.0, class_weight="balanced", n_jobs=-1, random_state=SEED, verbose=-1)
m2.fit(X2_tr, y_tr, eval_set=[(X2_va, y_va)], eval_metric="multi_logloss",
       callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
T_TRAIN["LightGBM"] = time.time() - t0
print(f"Mejor iteración: {m2.best_iteration_} | tiempo: {T_TRAIN['LightGBM']:.1f}s | "
      f"F1-macro(val)={f1_score(y_va, m2.predict(X2_va), average='macro'):.4f}")
""")

code(r"""
imp = pd.Series(m2.booster_.feature_importance("gain"), index=nombres2).sort_values(ascending=False).head(20)
plt.figure(figsize=(8, 6)); imp[::-1].plot.barh(color=["#d1495b" if n in NUM_FEATURES else "#2e86ab" for n in imp.index[::-1]])
plt.title("LightGBM: top-20 variables por ganancia (rojo = numéricas reseña/catálogo)")
guardar("m2_importancia")
""")

md(r"""
### M3 · Red neuronal recurrente BiGRU (Deep Learning, PyTorch)
*Justificación:* a diferencia de la bolsa de palabras, una red recurrente procesa el texto **como secuencia**,
por lo que modela el orden y el contexto ("not bad at all", "I wanted to love it, but…"). Arquitectura:

`tokens (160) → Embedding(96) → Dropout → BiGRU(96×2) → [mean-pool ‖ max-pool] ‖ 15 variables numéricas → Dense(128, ReLU) → Dropout → Dense(3, softmax)`

* Vocabulario de 30 000 tokens aprendido en train (`<pad>`, `<unk>`); truncado conservando inicio y final.
* Pérdida *cross-entropy* ponderada por clase, optimizador AdamW, *gradient clipping*, `ReduceLROnPlateau`
  y *early stopping* por F1-macro de validación (se guarda el mejor estado).
* Variables numéricas estandarizadas (`StandardScaler` ajustado en train).
""")

code(r"""
import torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from modelo_rnn import Vocabulario, BiGRUSentimiento, predecir_proba
torch.manual_seed(SEED); torch.set_num_threads(os.cpu_count())

vocab = Vocabulario(max_tokens=30_000, min_freq=3, max_len=160).fit(tr["texto_limpio"])
S_tr, S_va, S_te = (vocab.codificar(d["texto_limpio"].tolist()) for d in (tr, va, te))
scaler = StandardScaler().fit(F_tr.values)
N_tr, N_va, N_te = (scaler.transform(F.values).astype(np.float32) for F in (F_tr, F_va, F_te))
print("Tamaño de vocabulario:", len(vocab), "| secuencias train:", S_tr.shape)

m3 = BiGRUSentimiento(len(vocab), emb_dim=96, hidden=96, n_num=N_tr.shape[1])
print(m3); print("Parámetros entrenables:", sum(p.numel() for p in m3.parameters() if p.requires_grad))
""")

code(r"""
crit = nn.CrossEntropyLoss(weight=torch.tensor(PESOS, dtype=torch.float32))
opt = torch.optim.AdamW(m3.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=0)
EPOCHS, BS, PACIENCIA = int(os.environ.get("ACA_EPOCHS", 8)), 256, 2
hist, mejor_f1, sin_mejora, mejor_estado = [], -1, 0, None
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    m3.train(); perm = np.random.permutation(len(S_tr)); perdida = 0.0
    for i in range(0, len(perm), BS):
        b = perm[i:i + BS]
        xb, nb, yb = torch.from_numpy(S_tr[b]), torch.from_numpy(N_tr[b]), torch.from_numpy(y_tr[b])
        opt.zero_grad(); loss = crit(m3(xb, nb), yb); loss.backward()
        nn.utils.clip_grad_norm_(m3.parameters(), 1.0); opt.step(); perdida += loss.item() * len(b)
    p_va = predecir_proba(m3, S_va, N_va)
    f1v = f1_score(y_va, p_va.argmax(1), average="macro"); accv = accuracy_score(y_va, p_va.argmax(1))
    hist.append({"epoca": ep, "loss_train": perdida / len(perm), "f1_val": f1v, "acc_val": accv})
    sched.step(f1v)
    print(f"Época {ep}: loss={perdida/len(perm):.4f}  F1-macro(val)={f1v:.4f}  acc(val)={accv:.4f}  ({time.time()-t0:.0f}s)")
    if f1v > mejor_f1:
        mejor_f1, sin_mejora = f1v, 0
        mejor_estado = {k: v.clone() for k, v in m3.state_dict().items()}
    else:
        sin_mejora += 1
        if sin_mejora >= PACIENCIA: print("Early stopping."); break
m3.load_state_dict(mejor_estado)
T_TRAIN["BiGRU (red neuronal)"] = time.time() - t0
hist = pd.DataFrame(hist)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
hist.plot(x="epoca", y="loss_train", ax=ax[0], marker="o", title="Pérdida de entrenamiento", legend=False)
hist.plot(x="epoca", y=["f1_val", "acc_val"], ax=ax[1], marker="o", title="Validación")
guardar("m3_curvas")
""")

md(r"""
---
# PASO 4 — Evaluación comparativa en el conjunto de **test** (nunca visto)

Métricas: accuracy, **F1-macro** (principal), F1 ponderado, recall por clase, ROC-AUC one-vs-rest, tiempo de
entrenamiento y latencia de inferencia por reseña.
""")

code(r"""
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve,
                             precision_recall_fscore_support)
modelos = {
    "Regresión Logística": lambda: m1.predict_proba(Xt_te),
    "LightGBM": lambda: m2.predict_proba(X2_te),
    "BiGRU (red neuronal)": lambda: predecir_proba(m3, S_te, N_te),
}
PROBAS, filas = {}, []
for nombre, f in modelos.items():
    t0 = time.time(); P = f(); lat = (time.time() - t0) / len(te) * 1000
    PROBAS[nombre] = P; yp = P.argmax(1)
    p, r, f1c, _ = precision_recall_fscore_support(y_te, yp, labels=[0, 1, 2])
    filas.append({"Modelo": nombre, "Accuracy": accuracy_score(y_te, yp),
                  "F1-macro": f1_score(y_te, yp, average="macro"),
                  "F1-ponderado": f1_score(y_te, yp, average="weighted"),
                  "Recall negativo": r[0], "Recall neutro": r[1], "Recall positivo": r[2],
                  "Precisión negativo": p[0],
                  "ROC-AUC (OvR)": roc_auc_score(y_te, P, multi_class="ovr", average="macro"),
                  "Entrenamiento (s)": T_TRAIN[nombre], "Latencia (ms/reseña)": lat})
comparativa = pd.DataFrame(filas).set_index("Modelo")
comparativa.style.format("{:.4f}").highlight_max(subset=comparativa.columns[:8], color="#cfe8f3")
""")

code(r"""
for nombre, P in PROBAS.items():
    print(f"===== {nombre} =====")
    print(classification_report(y_te, P.argmax(1), target_names=ETIQUETAS, digits=4))
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, (nombre, P) in zip(axes, PROBAS.items()):
    cm = confusion_matrix(y_te, P.argmax(1), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2%", cmap="Blues", xticklabels=ETIQUETAS, yticklabels=ETIQUETAS, ax=ax, cbar=False)
    ax.set_title(nombre); ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
guardar("matrices_confusion")
""")

code(r"""
metricas_plot = ["Accuracy", "F1-macro", "F1-ponderado", "Recall negativo", "Recall neutro", "ROC-AUC (OvR)"]
ax = comparativa[metricas_plot].T.plot.bar(figsize=(12, 4.5), color=["#2e86ab", "#edae49", "#d1495b"], width=0.8)
ax.set_ylim(0.4, 1.0); ax.set_title("Comparativa de los 3 modelos en test"); ax.set_xticklabels(metricas_plot, rotation=0)
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7, rotation=90, padding=2)
guardar("comparativa_metricas")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for k, ax in enumerate(axes):
    for (nombre, P), col in zip(PROBAS.items(), ["#2e86ab", "#edae49", "#d1495b"]):
        fpr, tpr, _ = roc_curve(y_te == k, P[:, k])
        ax.plot(fpr, tpr, color=col, label=f"{nombre} (AUC={roc_auc_score(y_te == k, P[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_title(f"ROC — clase {ETIQUETAS[k]}"); ax.legend(fontsize=8)
guardar("curvas_roc")
""")

code(r"""
# Desempeño por categoría de producto (robustez entre dominios)
por_cat = []
for nombre, P in PROBAS.items():
    for c in CATEGORIAS:
        m = (te["categoria"] == c).values
        por_cat.append({"Modelo": nombre, "Categoría": c, "F1-macro": f1_score(y_te[m], P[m].argmax(1), average="macro")})
por_cat = pd.DataFrame(por_cat).pivot(index="Categoría", columns="Modelo", values="F1-macro")
ax = por_cat.plot.bar(figsize=(10, 4), color=["#d1495b", "#edae49", "#2e86ab"], rot=0)
ax.set_ylim(0.4, 0.9); ax.set_title("F1-macro por categoría"); guardar("f1_por_categoria")
por_cat.round(4)
""")

code(r"""
# Análisis de errores del mejor modelo
MEJOR = comparativa["F1-macro"].idxmax()
P = PROBAS[MEJOR]; yp = P.argmax(1)
err = te.assign(pred=[ETIQUETAS[i] for i in yp], conf=P.max(1))
err = err[err["pred"] != err["sentimiento"]].sort_values("conf", ascending=False)
print(f"Mejor modelo por F1-macro: {MEJOR}. Errores con mayor confianza:")
pd.set_option("display.max_colwidth", 160)
err[["texto", "rating", "sentimiento", "pred", "conf"]].head(8)
""")

md(r"""
### Interpretación de negocio

* **Clase negativa (clientes insatisfechos):** es la más importante para el negocio. Un *recall* alto significa
  que la mayoría de los clientes molestos se detectan y pueden escalarse a servicio al cliente antes de que
  abandonen la plataforma o dejen más reseñas negativas.
* **Clase neutra:** es intrínsecamente ambigua (una reseña de 3★ suele mezclar elogios y quejas), por eso todos
  los modelos tienen su menor desempeño aquí; muchos errores "graves" aparentes son reseñas cuyo texto
  contradice las estrellas.
* **Costo/beneficio:** la Regresión Logística entrena en segundos y predice en microsegundos; LightGBM
  incorpora el contexto del catálogo; la BiGRU entiende el orden de las palabras pero es la más costosa.
  La elección final depende del volumen (latencia) y de la importancia de captar matices.
""")

code(r"""
# Guardar artefactos para la app de Streamlit
import joblib
joblib.dump(modelo1, "models/m1_logreg.joblib", compress=3)
joblib.dump({"tfidf": tfidf2, "modelo": m2, "price_median": PRICE_MEDIAN}, "models/m2_lightgbm.joblib", compress=3)
torch.save({"estado": m3.state_dict(), "vocab_stoi": vocab.stoi, "max_len": vocab.max_len, "scaler": scaler,
            "price_median": PRICE_MEDIAN, "emb_dim": 96, "hidden": 96, "n_num": N_tr.shape[1]}, "models/m3_bigru.pt")

resumen_eda = {
    "n_resenas_total": int(len(reviews)), "n_productos": int(len(meta)), "n_modelado": int(len(data)),
    "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
    "distribucion": data["sentimiento"].value_counts(normalize=True).round(4).to_dict(),
    "por_categoria": resumen[["resenas", "productos", "usuarios", "rating_medio"]].round(3).reset_index().to_dict("records"),
    "best_C": BEST_C, "best_iter_lgbm": int(m2.best_iteration_), "historial_bigru": hist.round(4).to_dict("records"),
}
json.dump({"comparativa": comparativa.round(4).reset_index().to_dict("records"),
           "por_categoria": por_cat.round(4).reset_index().to_dict("records"),
           "matrices": {n: confusion_matrix(y_te, P.argmax(1)).tolist() for n, P in PROBAS.items()},
           "resumen": resumen_eda, "mejor_modelo": MEJOR},
          open("models/metricas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
te.sample(300, random_state=SEED)[["categoria", "title", "text", "rating", "helpful_vote", "verified_purchase",
    "n_images", "price", "rating_number", "n_features"]].to_csv("data/ejemplos_test.csv", index=False)
print({f: f"{os.path.getsize(os.path.join('models', f))/1e6:.1f} MB" for f in os.listdir("models")})
""")

md(r"""
---
# PASO 5 — Despliegue
La app `app.py` (Streamlit) carga los tres modelos y permite: (1) escribir una reseña y obtener en tiempo real
la predicción y probabilidades de los 3 modelos, (2) analizar un lote de reseñas desde CSV, (3) explorar la
comparativa de métricas y el EDA. Ejecutar con: `streamlit run app.py`.

# Conclusiones
1. Se integraron **dos fuentes** (reseñas + catálogo) de Amazon Reviews 2023 para 3 categorías
   (~1,3 M reseñas), con descarga en streaming, limpieza de vacíos/duplicados/HTML, imputación y control de fuga
   de información (`average_rating` excluida; estadísticos solo de train).
2. Los tres modelos superan ampliamente al azar (F1-macro ≈ 0,33) y a la clase mayoritaria; los resultados
   numéricos exactos se encuentran en la tabla comparativa de test.
3. El texto concentra casi toda la señal; las variables de catálogo y de la reseña aportan contexto adicional
   (longitud, popularidad, precio) visible en la importancia de LightGBM.
4. La clase *neutro* es el principal reto; como trabajo futuro: modelos Transformer (DistilBERT/RoBERTa),
   más categorías del dataset y regresión ordinal sobre las 5 estrellas.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "ACA1_AmazonReviews_ML.ipynb")
print("Notebook generado con", len(C), "celdas")
