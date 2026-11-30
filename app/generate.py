#aca se generan las respuestas

import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

# cliente de Google AI (Gemini)
client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# mdelo de generacion
MODEL = "gemini-3.6-flash"


def generate_answer(question, chunks):
    #Genera una respuesta basada en los chunks recuperados por ChromaDB

    # se construye el contexto enumeranfo [n] paraq ue pueda citar la informacion del md
    context = "\n\n".join(
        [f"[{i + 1}] {chunk}" for i, chunk in enumerate(chunks)]
    )

    prompt = f"""
Eres un asistente de orientacion vocacional especializado en las carreras de la Universidad Autonoma de Yucatán (UADY)

Tu funcion es ayudar a estudiantes a explorar licenciaturas e ingenierías basándote EXCLUSIVAMENTE en la informacion proporcionada en el contexto.

REGLAS OBLIGATORIAS:

1. Responde únicamente con la evidencia presente en los fragmentos.
2. No inventes informacion.
3. No utilices conocimiento externo.
4. Todas las afirmaciones importantes deben incluir citas como [1], [2], etc.
5. Si la informacion no aparece en los fragmentos, responde exactamente:

"No tengo evidencia suficiente para responder esa pregunta."

6. Cuando sea posible, menciona:
   - perfil de ingreso
   - perfil de egreso
   - campo laboral
   - duracion de la carrera
   - áreas de conocimiento

7. Responde siempre en español.

CONTEXTO:

{context}

PREGUNTA:

{question}

RESPUESTA:
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text