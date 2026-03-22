import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
from docx import Document

# Ruta de documentos
ruta = os.path.join(os.path.dirname(__file__), "docs")

oraciones = []
origen = []

# Leer archivos
for archivo in os.listdir(ruta):
    ruta_completa = os.path.join(ruta, archivo)
    texto = ""

    # TXT
    if archivo.endswith(".txt"):
        with open(ruta_completa, "r", encoding="utf-8") as f:
            texto = f.read()

    # PDF
    elif archivo.endswith(".pdf"):
        reader = PdfReader(ruta_completa)
        for page in reader.pages:
            if page.extract_text():
                texto += page.extract_text()

    # WORD
    elif archivo.endswith(".docx"):
        doc = Document(ruta_completa)
        for para in doc.paragraphs:
            texto += para.text + " "

    # Limpieza básica
    texto = texto.lower()

    # Separar por oraciones
    partes = texto.split(".")
    for p in partes:
        p = p.strip()
        if p != "":
            oraciones.append(p)
            origen.append(archivo)

# Verificar contenido
if len(oraciones) == 0:
    print("No se encontraron documentos válidos en la carpeta docs.")
    exit()

# Vectorización
vectorizer = TfidfVectorizer()
vectores = vectorizer.fit_transform(oraciones)

print("Sistema listo.\n")

while True:
    pregunta = input("Haz una pregunta (o escribe salir): ")

    if pregunta.lower() == "salir":
        break

    pregunta = pregunta.lower()
    pregunta_vec = vectorizer.transform([pregunta])
    similitudes = cosine_similarity(pregunta_vec, vectores)[0]

    indice = np.argmax(similitudes)
    mejor_similitud = similitudes[indice]

    # Filtro de relevancia
    if mejor_similitud < 0.1:
        print("\nNo se encontró información relevante.")
        print("-" * 40)
        continue

    print("\nRespuesta encontrada:\n")
    print(oraciones[indice].capitalize() + ".")
    print("Documento:", origen[indice])
    print("Similitud:", round(mejor_similitud, 3))
    print("-" * 40)