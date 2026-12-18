"""Funciones de limpieza e ingeniería de características compartidas por el
notebook de entrenamiento y la app de Streamlit (mismo preprocesamiento en
entrenamiento y en inferencia)."""
import html
import re

import numpy as np
import pandas as pd

ETIQUETAS = ["negativo", "neutro", "positivo"]
CATEGORIAS = ["All_Beauty", "Health_and_Personal_Care", "Digital_Music"]

_RE_HTML = re.compile(r"<[^>]+>")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_NO_ALNUM = re.compile(r"[^a-z0-9!?' ]+")
_RE_ESPACIOS = re.compile(r"\s+")

NUM_FEATURES = [
    "len_chars", "len_words", "n_exclam", "n_question", "upper_ratio",
    "helpful_vote_log", "verified_purchase", "n_images",
    "price_log", "price_missing", "rating_number_log", "n_features",
    "cat_All_Beauty", "cat_Health_and_Personal_Care", "cat_Digital_Music",
]


def rating_a_sentimiento(r):
    """1-2 estrellas -> negativo (0), 3 -> neutro (1), 4-5 -> positivo (2)."""
    return 0 if r <= 2 else (1 if r == 3 else 2)


def texto_crudo(title, text):
    t = f"{title or ''}. {text or ''}"
    t = html.unescape(t)
    t = _RE_HTML.sub(" ", t)
    return _RE_ESPACIOS.sub(" ", t).strip(" .")


def limpiar_texto(t):
    """Normalización para los modelos: minúsculas, sin URLs/HTML/símbolos.
    Se conservan ! ? y apóstrofes (aportan señal de sentimiento: "don't", "!!!")."""
    t = (t or "").lower()
    t = _RE_URL.sub(" ", t)
    t = _RE_NO_ALNUM.sub(" ", t)
    t = t.replace("!", " ! ").replace("?", " ? ")
    return _RE_ESPACIOS.sub(" ", t).strip()


def features_numericas(df, price_median):
    """df debe tener: texto (crudo), helpful_vote, verified_purchase, n_images,
    price, rating_number, n_features, categoria.
    price_median: mediana del precio calculada SOLO en entrenamiento (imputación)."""
    out = pd.DataFrame(index=df.index)
    txt = df["texto"].fillna("")
    out["len_chars"] = np.log1p(txt.str.len())
    out["len_words"] = np.log1p(txt.str.split().str.len().fillna(0))
    out["n_exclam"] = txt.str.count("!").clip(upper=20)
    out["n_question"] = txt.str.count(r"\?").clip(upper=20)
    letras = txt.str.count(r"[A-Za-z]").replace(0, 1)
    out["upper_ratio"] = txt.str.count(r"[A-Z]") / letras
    out["helpful_vote_log"] = np.log1p(df["helpful_vote"].fillna(0).clip(lower=0))
    out["verified_purchase"] = df["verified_purchase"].fillna(False).astype(int)
    out["n_images"] = df["n_images"].fillna(0).clip(upper=10)
    out["price_missing"] = df["price"].isna().astype(int)
    out["price_log"] = np.log1p(df["price"].fillna(price_median).clip(lower=0))
    out["rating_number_log"] = np.log1p(df["rating_number"].fillna(0))
    out["n_features"] = df["n_features"].fillna(0)
    for c in CATEGORIAS:
        out[f"cat_{c}"] = (df["categoria"] == c).astype(int)
    return out[NUM_FEATURES].astype("float32")
