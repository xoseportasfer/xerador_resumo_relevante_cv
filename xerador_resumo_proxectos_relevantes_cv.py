import os
from dotenv import load_dotenv, find_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuración inicial
_ = load_dotenv(find_dotenv())
# Temperatura baja para asegurar que la extracción sea fiel al contenido del PDF
llm = ChatOllama(model="mistral", temperature=0.1)

# 2. CARGA DEL CV (Carpeta data_cv)
path_data_cv = "./data_cv"
loader = DirectoryLoader(path_data_cv, glob="./*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()

# 3. Fragmentación estratégica
# Chunks de 2000 para capturar descripciones completas de proyectos complejos
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
splits = text_splitter.split_documents(docs)

# 4. Vectorstore
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=OllamaEmbeddings(model="qwen3-embedding")
)
# Aumentamos k para recuperar suficiente contexto para las listas largas
retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

# 5. Prompt de Extracción de Proyectos IA
system_prompt = (
    "Eres un experto en IA y Ciencia de Datos especializado en auditoría de portfolios tecnológicos. "
    "Tu tarea es analizar el CV y extraer exclusivamente proyectos relacionados con Inteligencia Artificial "
    "(Machine Learning, Deep Learning, NLP, Computer Vision, RAG, Agentes, etc.)."
    "\n\n"
    "Debes organizar la respuesta en tres secciones estrictas:\n\n"
    "SECCIÓN 1: Los 10 proyectos de IA más relevantes (Nombre, Tecnología clave e Impacto).\n"
    "SECCIÓN 2: Los 20 proyectos/hitos de IA más significativos (incluyendo implementaciones menores o experimentos).\n"
    "SECCIÓN 3: Los 15 contenidos técnicos de IA más relevantes (conceptos, algoritmos específicos o arquitecturas dominadas).\n"
    "\n\n"
    "Usa viñetas para las listas y asegúrate de que cada elemento sea único y extraído del contexto proporcionado."
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "Genera el reporte detallado de proyectos y contenidos de IA basado en mi CV."),
    ]
)

# 6. Cadena de procesamiento
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 7. Ejecución
print("\n--- 🤖 Extrayendo Portfolio de IA ---")
response = rag_chain.invoke({"input": "Extrae las listas de proyectos y contenidos de IA."})

print("\n--- INFORME TÉCNICO DE CAPACIDADES IA ---\n")
print(response["answer"])