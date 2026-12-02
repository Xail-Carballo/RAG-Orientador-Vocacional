
import chromadb
client = chromadb.PersistentClient(
    path="chroma"
)

# guarda todos los fragmentos de informacion de las carreras
collection = client.get_or_create_collection(
    name="documents_v2",
    metadata={"hnsw:space": "cosine"}
)

def add_chunks(chunks, embeddings, source):

    ids = []
    metadatas = []

    for i, chunk in enumerate(chunks):

        # cada fragmento necesita un identificador unico
        ids.append(f"{source}_{i}")

        # luego estos datos nos serviran para mostrar
        # de donde salio la respuesta encontrada
        metadatas.append(
            {
                "source": source,
                "chunk": i
            }
        )

    # guarda o actualiza los fragmentos si ya existen
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )


def search(query_embedding, top_k=10):

    # busca los fragmentos que mas se parecen a la pregunta hecha por el estudiante
    total = collection.count()

    if total == 0:
        return None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results


def count_chunks():

    # sirve para verificar si ya existe informacion
    # cargada dentro de la coleccion
    return collection.count()
