import os
from dotenv import load_dotenv, find_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuración de entorno
_ = load_dotenv(find_dotenv())
# Temperatura 0.2: Equilibrio entre precisión técnica y redacción comercial
llm = ChatOllama(model="mistral", temperature=0.2)

# 2. Carga Masiva (Base de datos de CVs de empleados)
path_data_cv = "./data_cv"
loader = DirectoryLoader(path_data_cv, glob="./*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()

# 3. Fragmentación orientada a hitos
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1800, chunk_overlap=300)
splits = text_splitter.split_documents(docs)

# 4. Vectorstore (Memoria corporativa de talento)
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=OllamaEmbeddings(model="qwen3-embedding")
)
# Recuperamos k=15 para cruzar experiencias de diferentes empleados
retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

# 5. Prompt de Consultoría (Generador de Casos de Éxito)
system_prompt = (
    "Eres un Consultor de Preventa y Director Técnico (CTO) en una consultora tecnológica de élite. "
    "Tu misión es transformar el contenido técnico de los CVs en un catálogo de capacidades comerciales. "
    "\n\n"
    "Para cada caso de éxito detectado, genera una ficha con el siguiente formato:\n"
    "1. [Nombre del Proyecto / Solución]: Título atractivo para un cliente.\n"
    "2. [Desafío Técnico]: El problema complejo que se resolvió.\n"
    "3. [Capacidades Clave]: Stack tecnológico (ej. LangChain, Python, Ollama).\n"
    "4. [Valor de Negocio]: El impacto o beneficio obtenido (ej. eficiencia, ahorro, innovación).\n"
    "\n\n"
    "Divide la respuesta en categorías: IA Generativa, Machine Learning,Arquitectura Cloud y Automatización."
    "\n\n"
    "CONTEXTO DE CAPACIDADES INTERNAS:\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Genera un catálogo de casos de éxito y capacidades técnicas basado en nuestro talento interno."),
])

# 6. Ejecución del Pipeline
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

print("\n--- 💼 Generando Catálogo de Capacidades para Preventa ---")
response = rag_chain.invoke({"input": "Resume los casos de éxito técnicos del equipo. Dame por lo menos 20 ejemplos con sus respectivas fichas."})

print("\n--- CATÁLOGO DE SOLUCIONES CORPORATIVAS ---\n")
print(response["answer"])