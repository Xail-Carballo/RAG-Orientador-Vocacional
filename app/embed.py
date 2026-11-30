import os

from dotenv import load_dotenv
from google import genai

# cargamos variables del .env antes de armar el cliente
load_dotenv()

# tomamos la api key desde entorno
client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# dejamos fijo el modelo de embeddings 
EMBED_MODEL = "gemini-embedding-001"

#recibe la ´regunta
def get_embedding(text: str):

    # mandamos el texto tal cual para obtener su vector en el mismo espacio
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text
    )

    # devolvemos solo el arreglo numerico del primer resultado
    return response.embeddings[0].values