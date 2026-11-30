import chromadb


# aqui se guardara el indice de forma permanente
# asi no perdemos todo cada vez que reiniciamos la api
client = chromadb.PersistentClient(
    path="chroma"
)


# guarda todos los fragmentos de informacion de las carreras
collection = client.get_or_create_collection(
    name="documents"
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

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )


def search(query_embedding, top_k=3):

    # busca los fragmentos que mas se parecen a la pregunta hecha por el estudiante
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


def count_chunks():

    # sirve para verificar si ya existe informacion
    # cargada dentro de la coleccion
    return collection.count()