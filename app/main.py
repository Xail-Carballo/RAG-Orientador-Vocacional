from pathlib import Path

from fastapi import FastAPI

from app.chunk import chunk_text
from app.embed import get_embedding
from app.generate import generate_answer

from app.store import (
    add_chunks,
    search,
    count_chunks
)

# instancia principal de la api para orientacion vocacional
app = FastAPI(
    title="Atenea - Orientacion Vocacional UADY"
)


@app.get("/health")
def health():

    # check para confirmar que el servidor levanto bien
    return {
        "status": "ok"
    }


@app.post("/ingest")
def ingest():

    # por ahora toda la base de conocimiento sale de este archivo local
    file_path = Path(
        "data/carreras_uady.md"
    )

    # validamos antes de intentar leer para devolver error controlado
    if not file_path.exists():

        return {
            "success": False,
            "message": "No se encontro carreras_uady.md"
        }

    #  utf-8 para no romper acentos ni caracteres especiales del md
    text = file_path.read_text(
        encoding="utf-8"
    )

    # partimos el texto en bloques usandp chunk.py
    chunks = chunk_text(text)

    embeddings = []

    # generamos un vector por cada chunk 
    for chunk in chunks:

        embedding = get_embedding(chunk)

        embeddings.append(embedding)

    # guardamos textos y vectores juntos en chroma 
    add_chunks(
        chunks=chunks,
        embeddings=embeddings,
        source="carreras_uady.md"
    )

    return {
        "success": True,
        "documents": 1,
        "chunks": len(chunks)
    }


@app.post("/query")
def query(
        question: str,
        top_k: int = 3
):

    # cortamos rapido si mandan cadena vacia o puros espacios
    if not question.strip():

        return {
            "answer": "Escribe una pregunta",
            "citations": [],
            "abstained": True
        }

    # evitamos buscar si todavia no se ha corrido el endpoint de ingest
    if count_chunks() == 0:

        return {
            "answer": "No hay documentos indexados",
            "citations": [],
            "abstained": True
        }

    # vectorizamos la pregunta para poder compararla contra los chunks en chroma
    question_embedding = get_embedding(
        question
    )

    # traemos los k fragmentos mas cercanos semanticamente
    results = search(
        question_embedding,
        top_k
    )

    # chroma devuelve listas anidadas por batch asi que tomamos el primer indice
    docs = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # si ni el match mas cercano baja del umbral preferimos no inventar respuesta
    if min(distances) > 1.2:

        return {
            "answer": "No tengo evidencia suficiente para responder esa pregunta.",
            "citations": [],
            "abstained": True
        }

    # le pasamos solo los fragmentos filtrados al modelo para acotar la respuesta
    answer = generate_answer(
        question,
        docs
    )

    citations = []

    # empaquetamos fuente indice score y texto original para trazabilidad
    for doc, metadata, score in zip(
            docs,
            metadatas,
            distances
    ):

        citations.append(
            {
                "source": metadata["source"],
                "chunk": metadata["chunk"],
                "score": score,
                "text": doc
            }
        )

    return {
        "answer": answer,
        "citations": citations,
        "abstained": False
    }