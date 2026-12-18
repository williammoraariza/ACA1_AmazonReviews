"""
Descarga e integración de Amazon Reviews 2023 (McAuley Lab, Hugging Face).

Lee en streaming (línea a línea, sin cargar el archivo completo en memoria) las
reseñas y los metadatos de catálogo de 3 categorías y guarda versiones reducidas
en Parquet:
  data/reviews.parquet  -> reseñas (rating, título, texto, asin, usuario, fecha...)
  data/meta.parquet     -> catálogo (precio, rating promedio, nº de ratings, tienda...)

Uso:  python src/descargar_datos.py
"""
import json
import os
import sys

import pandas as pd
import requests

BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
CATEGORIAS = ["All_Beauty", "Health_and_Personal_Care", "Digital_Music"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)


def stream_jsonl(url):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                yield json.loads(line)


def descargar_reviews(cat):
    rows = []
    for i, d in enumerate(stream_jsonl(f"{BASE}/review_categories/{cat}.jsonl")):
        rows.append({
            "categoria": cat,
            "rating": d.get("rating"),
            "title": d.get("title"),
            "text": d.get("text"),
            "asin": d.get("asin"),
            "parent_asin": d.get("parent_asin"),
            "user_id": d.get("user_id"),
            "timestamp": d.get("timestamp"),
            "helpful_vote": d.get("helpful_vote"),
            "verified_purchase": d.get("verified_purchase"),
            "n_images": len(d.get("images") or []),
        })
        if i % 200000 == 0:
            print(f"  {cat} reviews: {i:,}", flush=True)
    return pd.DataFrame(rows)


def _precio(p):
    try:
        return float(str(p).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None


def descargar_meta(cat):
    rows = []
    for d in stream_jsonl(f"{BASE}/meta_categories/meta_{cat}.jsonl"):
        rows.append({
            "parent_asin": d.get("parent_asin"),
            "main_category": d.get("main_category"),
            "product_title": d.get("title"),
            "average_rating": d.get("average_rating"),
            "rating_number": d.get("rating_number"),
            "price": _precio(d.get("price")),
            "store": d.get("store"),
            "n_features": len(d.get("features") or []),
            "n_desc": len(d.get("description") or []),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cats = sys.argv[1:] or CATEGORIAS
    reviews, metas = [], []
    for c in cats:
        print(f"Descargando {c} ...", flush=True)
        reviews.append(descargar_reviews(c))
        m = descargar_meta(c)
        m["categoria"] = c
        metas.append(m)
        print(f"  OK {c}: {len(reviews[-1]):,} reseñas, {len(m):,} productos", flush=True)
    pd.concat(reviews, ignore_index=True).to_parquet(os.path.join(OUT, "reviews.parquet"), index=False)
    pd.concat(metas, ignore_index=True).drop_duplicates("parent_asin").to_parquet(
        os.path.join(OUT, "meta.parquet"), index=False)
    print("Listo.")
