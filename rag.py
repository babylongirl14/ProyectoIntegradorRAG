import os
import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
from docx import Document
from openai import OpenAI


# Cargar API key
load_dotenv()
client = OpenAI()


# Ruta de documentos
ruta = os.path.join(os.path.dirname(__file__), "docs")

chunks = []
metadata = []

# Ingesta + Metadata

# Leer archivos
for archivo in os.listdir(ruta):
    ruta_completa = os.path.join(ruta, archivo)

 # PDF
    if archivo.endswith(".pdf"):
        reader = PdfReader(ruta_completa)

        for i, page in enumerate(reader.pages):
            texto = page.extract_text()
            if texto:
                partes = texto.lower().split(".")
                for p in partes:
                    p = p.strip()
                    if p:
                        chunks.append(p)
                        metadata.append(f"{archivo} - página {i+1}")

    # WORD
    elif archivo.endswith(".docx"):
        doc = Document(ruta_completa)
        texto = ""

        for para in doc.paragraphs:
            texto += para.text + " "
        
        partes = texto.lower().split(".")
        for p in partes:
            p = p .strip()
            if p:
                chunks.append(p)
                metadata.append(f"{archivo}")
    # TXT
    elif archivo.endswith(".txt"):
        with open(ruta_completa, "r", encoding="utf-8") as f:
            texto = f.read().lower()

            partes = texto.split(".")
            for p in partes:
                p = p.strip()
                if p:
                   chunks.append(p)
                   metadata.append(f"{archivo}") 

# Validación 
if len(chunks) == 0:
    print("No se encontraron documentos.")
    exit()

# Vectorización
vectorizer = TfidfVectorizer()
vectores = vectorizer.fit_transform(chunks)

print("Sistema listo.\n")

# LOOP principal 
while True:
    pregunta = input("Haz una pregunta (o escribe salir): ")

    if pregunta.lower() == "salir":
        break

    pregunta_vec = vectorizer.transform([pregunta.lower()])
    similitudes = cosine_similarity(pregunta_vec, vectores)[0]

    # TOP-K
    top_k = 3
    indices = np.argsort(similitudes)[-top_k:][::-1]

    # 🔹 Validar que sí hay resultados
    if len(indices) == 0:
        print("\nNo se encontró información.")
        print("-" * 50)
        continue

    # 🔹 Validar similitud
    if similitudes[indices[0]] < 0.1:
        print("\nNo se encontró información suficiente.")
        print("-" * 50)
        continue

    # Contexto 
    contexto = ""
    fuentes = []

    for i in indices:
        contexto += chunks[i] + "\n"
        fuentes.append(metadata[i])

    # Prompt RAG
    prompt = f"""
Responde únicamente con la información proporcionada.
Si no hay suficiente información, di: "No se encontró información suficiente."

Contexto:
{contexto}

Pregunta:
{pregunta}
"""

    # Llama al modelo 
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        respuesta = response.choices[0].message.content

    except Exception as e:
        print("\n⚠️ No se pudo usar el modelo (sin saldo o error).")
        print("Mostrando mejor resultado encontrado:\n")

        respuesta = chunks[indices[0]]

    # OUTPUT
    print("\nRespuesta:\n")
    print(respuesta)

    print("\nFuentes:")
    for f in set(fuentes):
        print("-", f)

    print("-" * 50)
