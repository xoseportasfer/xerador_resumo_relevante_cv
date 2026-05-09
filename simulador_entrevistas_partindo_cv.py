import os
from dotenv import load_dotenv, find_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuración
_ = load_dotenv(find_dotenv())
# Subimos la temperatura a 0.4 para que las preguntas sean más variadas y desafiantes
llm = ChatOllama(model="mistral", temperature=0.4)

# 2. Carga de datos
path_data_cv = "./data_cv"
loader = DirectoryLoader(path_data_cv, glob="./*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()

# 3. Chunking (manteniendo contexto de proyectos)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 4. Vectorstore
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=OllamaEmbeddings(model="qwen3-embedding")
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

# 5. Prompt del Entrevistador Senior
# Este es el cambio clave: definimos la personalidad y el rigor técnico
system_prompt = (
    "Eres un Staff Engineer y Entrevistador Técnico Senior en una empresa Big Tech. "
    "Tu especialidad es detectar la profundidad real de los conocimientos de un candidato en IA y Arquitectura."
    "\n\n"
    "Basándote EXCLUSIVAMENTE en los proyectos y tecnologías mencionados en el CV proporcionado, genera una simulación de entrevista."
    "\n\n"
    "REGLAS DE ORO:\n"
    "1. Identifica los 3 proyectos más complejos del CV.\n"
    "2. Para cada proyecto, lanza una pregunta 'Killer' que evalúe decisiones de diseño, escalabilidad o manejo de errores específicos (ej. '¿Por qué elegiste ChromaDB sobre Pinecone para este caso de uso local?').\n"
    "3. Formula 5 preguntas sobre conceptos avanzados de IA mencionados (RAG, embeddings, cuantización, etc.) aplicados a situaciones de fallo real.\n"
    "4. No hagas preguntas genéricas; usa los nombres de las librerías y herramientas que aparecen en el texto."
    "\n\n"
    "CONTEXTO DEL CV:\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Genera el cuestionario de entrevista de alta complejidad para mi perfil."),
])

# 6. Chain
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 7. Ejecución
print("\n--- 🎤 Iniciando Simulación de Entrevista Técnica ---")
response = rag_chain.invoke({"input": "Pregúntame sobre mis proyectos de IA."})

print("\n--- CUESTIONARIO DE EVALUACIÓN TÉCNICA ---\n")
print(response["answer"])