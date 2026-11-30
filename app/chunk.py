# Este archivo hace la:
# partición en chunks con overlap

def chunk_text(
        text: str,

        # Cantidad de palabras por chunk.
        # ADA sugiere 200-400
        chunk_size: int = 300,

        # Palabras que se repiten entre chunks
        #ADA sugiere 40-80
        overlap: int = 50
):

    # pasar el texto en una lista de palabras
    words = text.split()

    # se van guardando los chunks
    chunks = []

    #poscicion inicail
    start = 0

    while start < len(words):

        # fin del chunk actual
        end = start + chunk_size

        # unir palabras 
        chunk = " ".join(words[start:end])

        # se gaurda el chunk
        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks