import os
from dotenv import load_dotenv, find_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuración de entorno
_ = load_dotenv(find_dotenv())
llm = ChatOllama(model="mistral", temperature=0.1)

# 2. Carga y Procesamiento (Igual al anterior, pero con foco en el Portfolio)
path_data_cv = "./data_cv"
loader = DirectoryLoader(path_data_cv, glob="./*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()

vectorstore = Chroma.from_documents(
    documents=docs, 
    embedding=OllamaEmbeddings(model="qwen3-embedding")
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# 3. Prompt de Transformación a HTML/JSON
system_prompt = (
    "Eres un Diseñador Web Front-end y Experto en UX. Tu trabajo es convertir un CV en un Portfolio Web profesional."
    "\n\n"
    "INSTRUCCIONES:\n"
    "1. Extrae los 6 proyectos de IA más visuales y técnicos.\n"
    "2. Genera un archivo HTML único (usando Tailwind CSS via CDN) que contenga:\n"
    "   - Hero section con el nombre y perfil profesional.\n"
    "   - Grid de tarjetas para los proyectos (Título, Tecnologías, Descripción breve).\n"
    "   - Sección de Skills técnicas.\n"
    "3. No inventes datos. Si no hay suficiente información, usa solo lo disponible.\n"
    "4. Devuelve ÚNICAMENTE el código HTML completo."
    "\n\n"
    "CONTEXTO DEL CV:\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Genera mi portfolio web profesional basado en mis proyectos de IA."),
])

# 4. Pipeline
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

combine_docs_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 5. Ejecución y Guardado
print("\n--- 🌐 Generando Portfolio Web Estático ---")
response = rag_chain.invoke({"input": "Crea el código HTML de mi portfolio."})

# Guardar el resultado en un archivo
with open("portfolio_ia.html", "w", encoding="utf-8") as f:
    f.write(response["answer"])

print("\n✅ Exportado a 'portfolio_ia.html'. Se puede abrir en el navegador.")