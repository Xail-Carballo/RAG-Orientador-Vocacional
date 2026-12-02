
from pathlib import Path

from fastapi import FastAPI

from app.chunk import chunk_text
from app.embed import get_embedding

#generador de respuestas pediente
#from app.generate import generate_answer

from app.store import (
    add_chunks,
    search,
    count_chunks
)


# instancia de la api
app = FastAPI(
    title="Orientacion Vocacional : Carreras en la UADY"
)


@app.get("/health")
def health():

    # check para confirmar que el servidor encendio bien
    return {
        "status": "ok"
    }


@app.post("/ingest")
def ingest():

    # cualquier archivo md dentro de data sera añadido
    data_folder = Path("data")
    if not data_folder.exists():
        return {
            "success": False,
            "message": "No existe la carpeta data"
        }

    total_chunks = 0
    total_documents = 0

    # buscamos todos los markdown disponibles
    md_files = list(
        data_folder.glob("*.md")
    )

    if not md_files:

        return {
            "success": False,
            "message": "No se encontraron archivos md"
        }

    # recorremos cada documento
    for file_path in md_files:
        total_documents += 1

        # leemos el documento completo
        text = file_path.read_text(
            encoding="utf-8"
        )

        # dividimos el texto en fragmentos llamando la funcion chunk
        chunks = chunk_text(text)
        embeddings = []

        # cada fragmento necesita su embedding
        # para poder buscarse despues
        for chunk in chunks:
            embedding = get_embedding(
                chunk
            )
            embeddings.append(
                embedding
            )

        # se guarda el nombre real del archivo chunk y embedings
        add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            source=file_path.name
        )

        total_chunks += len(chunks)

    return {
        "success": True,
        "documents": total_documents,
        "chunks": total_chunks
    }


@app.post("/query")
def query(
        question: str,
        top_k: int = 10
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
            "answer": "No hay documentos ",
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

    # le pasamos los fragmentos recuperados al modelo para acotar la respuesta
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
