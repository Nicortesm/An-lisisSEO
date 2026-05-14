#!/usr/bin/env python3
"""ABM profile-level OSINT + NLP analyzer.

Uso rápido:
  python abm_profile_analysis.py --input perfiles.csv --output-dir ./abm_outputs

CSV esperado (columnas mínimas):
  nombre, empresa

Columnas opcionales:
  linkedin_url, notas_linkedin, notas_propias, pais, rol
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

SPANISH_STOPWORDS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para", "con",
    "no", "una", "su", "al", "lo", "como", "más", "pero", "sus", "le", "ya", "o", "este", "sí",
    "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "también", "me", "hasta", "hay", "donde",
    "quien", "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese",
    "eso", "ante", "ellos", "e", "esto", "mí", "antes", "algunos", "qué", "unos", "yo", "otro", "otras",
    "otra", "él", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella",
    "estar", "estas", "algunas", "algo", "nosotros", "mi", "mis", "tú", "te", "ti", "tu", "tus",
}

PAIN_KEYWORDS = {
    "costos": ["costos", "presupuesto", "gasto", "eficiencia", "ahorro"],
    "riesgo": ["riesgo", "incertidumbre", "compliance", "regulatorio", "seguridad"],
    "crecimiento": ["crecer", "escalar", "expansión", "pipeline", "demanda"],
    "operación": ["operación", "proceso", "cuello de botella", "manual", "integración"],
    "talento": ["talento", "contratación", "retención", "equipo", "skills"],
}

INTEREST_KEYWORDS = {
    "ia": ["ia", "inteligencia artificial", "machine learning", "automatización", "llm"],
    "datos": ["analytics", "datos", "bi", "dashboard", "insight"],
    "transformacion_digital": ["transformación digital", "innovación", "cloud", "saas", "plataforma"],
    "ciberseguridad": ["ciberseguridad", "zero trust", "ransomware", "seguridad"],
    "go_to_market": ["abm", "ventas", "marketing", "lead", "revenue"],
}


@dataclass
class ProfileResult:
    nombre: str
    empresa: str
    resumen: str
    top_unigrams: List[str]
    top_bigrams: List[str]
    top_trigrams: List[str]
    pains: Dict[str, int]
    interests: Dict[str, int]
    topics: List[str]


def normalize_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\wáéíóúñü\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def combine_profile_text(row: pd.Series) -> str:
    fields = [
        row.get("rol", ""),
        row.get("empresa", ""),
        row.get("notas_linkedin", ""),
        row.get("notas_propias", ""),
    ]
    return normalize_text(" ".join(str(f) for f in fields if pd.notna(f)))


def extract_ngrams(text: str, ngram_range: Tuple[int, int], top_k: int = 12) -> List[str]:
    vec = CountVectorizer(ngram_range=ngram_range, stop_words=list(SPANISH_STOPWORDS), min_df=1)
    X = vec.fit_transform([text])
    if X.shape[1] == 0:
        return []
    counts = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    idx = counts.argsort()[::-1][:top_k]
    return [f"{terms[i]} ({int(counts[i])})" for i in idx]


def score_taxonomy(text: str, taxonomy: Dict[str, List[str]]) -> Dict[str, int]:
    result = {}
    for label, kws in taxonomy.items():
        result[label] = sum(text.count(kw) for kw in kws)
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))


def global_topics(corpus: List[str], n_topics: int = 4, n_top_words: int = 6) -> List[List[str]]:
    corpus = [c for c in corpus if c.strip()]
    if len(corpus) < 2:
        return []
    vec = TfidfVectorizer(stop_words=list(SPANISH_STOPWORDS), max_features=1500, ngram_range=(1, 2))
    X = vec.fit_transform(corpus)
    if X.shape[1] == 0:
        return []
    n_topics = max(1, min(n_topics, X.shape[0], X.shape[1]))
    model = NMF(n_components=n_topics, random_state=42)
    model.fit(X)
    terms = np.array(vec.get_feature_names_out())
    topics = []
    for comp in model.components_:
        top_idx = comp.argsort()[::-1][:n_top_words]
        topics.append([terms[i] for i in top_idx])
    return topics


def profile_summary(name: str, company: str, pains: Dict[str, int], interests: Dict[str, int]) -> str:
    top_pains = [k for k, v in pains.items() if v > 0][:2]
    top_interests = [k for k, v in interests.items() if v > 0][:2]
    p = ", ".join(top_pains) if top_pains else "sin dolor dominante explícito"
    i = ", ".join(top_interests) if top_interests else "sin interés dominante explícito"
    return f"{name} ({company}) muestra señales de dolor en {p} e interés en {i}."


def run(input_csv: Path, output_dir: Path) -> None:
    df = pd.read_csv(input_csv)
    required = {"nombre", "empresa"}
    if not required.issubset(df.columns):
        raise ValueError(f"El CSV debe incluir columnas mínimas: {required}")

    for col in ["linkedin_url", "notas_linkedin", "notas_propias", "pais", "rol"]:
        if col not in df.columns:
            df[col] = ""

    df["texto_analisis"] = df.apply(combine_profile_text, axis=1)
    topics_all = global_topics(df["texto_analisis"].tolist())

    results: List[ProfileResult] = []
    for _, row in df.iterrows():
        text = row["texto_analisis"]
        pains = score_taxonomy(text, PAIN_KEYWORDS)
        interests = score_taxonomy(text, INTEREST_KEYWORDS)
        results.append(
            ProfileResult(
                nombre=row["nombre"],
                empresa=row["empresa"],
                resumen=profile_summary(row["nombre"], row["empresa"], pains, interests),
                top_unigrams=extract_ngrams(text, (1, 1), top_k=10),
                top_bigrams=extract_ngrams(text, (2, 2), top_k=10),
                top_trigrams=extract_ngrams(text, (3, 3), top_k=10),
                pains=pains,
                interests=interests,
                topics=[" | ".join(t) for t in topics_all],
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "nombre": r.nombre,
            "empresa": r.empresa,
            "resumen": r.resumen,
            "top_unigrams": " || ".join(r.top_unigrams),
            "top_bigrams": " || ".join(r.top_bigrams),
            "top_trigrams": " || ".join(r.top_trigrams),
            "pains": json.dumps(r.pains, ensure_ascii=False),
            "interests": json.dumps(r.interests, ensure_ascii=False),
            "topics_globales": " || ".join(r.topics),
        })

    out_csv = output_dir / "analisis_abm_perfiles.csv"
    out_json = output_dir / "analisis_abm_perfiles.json"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"✅ Análisis generado: {out_csv}")
    print(f"✅ Reporte JSON:      {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Análisis ABM de perfiles (persona-level) con NLP.")
    p.add_argument("--input", required=True, type=Path, help="CSV con perfiles objetivo")
    p.add_argument("--output-dir", default=Path("./abm_outputs"), type=Path, help="Directorio de salida")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output_dir)
