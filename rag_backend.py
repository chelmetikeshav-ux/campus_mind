import os
from io import BytesIO  
from pypdf import PdfReader
from docx import Document as DocxDocument
from PIL import Image
import numpy as np
import easyocr
import chromadb
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

DB_DIR = "./chroma_db"
COLLECTION_NAME = "campus_docs"

# 1. EasyOCR Reader Singleton
_ocr_reader = None

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(['en'], gpu=False)
    return _ocr_reader

# 2. Embedding Model Initializer
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 3. Persistent Chroma Client
def get_persistent_client():
    return chromadb.PersistentClient(path=DB_DIR)

def reset_vector_db():
    client = get_persistent_client()
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

# 4. Multi-Format Text Extractor (PDF, DOCX, TXT, Image OCR)
def extract_text_from_bytes(bytes_data, filename):
    ext = os.path.splitext(filename)[1].lower()
    extracted_text = ""
    
    if ext == ".pdf":
        pdf_file = BytesIO(bytes_data)
        pdf_reader = PdfReader(pdf_file)
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"
                
    elif ext in [".docx", ".doc"]:
        docx_file = BytesIO(bytes_data)
        doc = DocxDocument(docx_file)
        extracted_text = "\n".join([p.text for p in doc.paragraphs if p.text])
        
    elif ext == ".txt":
        extracted_text = bytes_data.decode("utf-8", errors="ignore")
        
    elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
        image = Image.open(BytesIO(bytes_data)).convert('RGB')
        image_np = np.array(image)
        reader = get_ocr_reader()
        results = reader.readtext(image_np, detail=0)
        extracted_text = "\n".join(results)
        
    return extracted_text.strip()

# 5. Document Ingestion Pipeline
def process_uploaded_file(file_source, filename="document.pdf"):
    embeddings = get_embeddings()
    
    if isinstance(file_source, str) and os.path.exists(file_source):
        with open(file_source, "rb") as f:
            bytes_data = f.read()
        doc_name = filename if filename != "document.pdf" else os.path.basename(file_source)
        actual_name = os.path.basename(file_source)
    elif hasattr(file_source, "getvalue"):
        bytes_data = file_source.getvalue()
        actual_name = getattr(file_source, "name", filename)
        doc_name = filename if filename != "document.pdf" else actual_name
    elif hasattr(file_source, "read"):
        bytes_data = file_source.read()
        actual_name = getattr(file_source, "name", filename)
        doc_name = filename if filename != "document.pdf" else actual_name
    else:
        raise ValueError("Invalid file input provided.")

    if not bytes_data:
        raise ValueError("Uploaded file buffer is completely empty.")
        
    extracted_text = extract_text_from_bytes(bytes_data, actual_name)
    if not extracted_text:
        raise ValueError(f"Could not extract readable text from '{doc_name}'.")
        
    doc = Document(page_content=extracted_text, metadata={"source": doc_name})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents([doc])
    
    client = get_persistent_client()
    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )
    vector_store.add_documents(chunks)

# 6. Conversational RAG Chain
def get_rag_chain():
    client = get_persistent_client()
    existing_collections = [c.name for c in client.list_collections()]
    if COLLECTION_NAME not in existing_collections:
        return None
        
    embeddings = get_embeddings()
    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )
    
    if vector_store._collection.count() == 0:
        return None
        
    retriever = vector_store.as_retriever(search_kwargs={"k": 7})
    llm = ChatOllama(model="llama3.2", temperature=0.2)

    # 1. Universal Standalone Question Generator
    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an AI that re-contextualizes user follow-up questions. "
            "Given the chat history and the user's latest query, rewrite it into a complete, standalone question "
            "that captures the full context (topic, department, semester, exam, certificate, or event). "
            "Do not answer it—only reformulate it into a clean search query."
        )),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])
    
    rephrase_chain = rephrase_prompt | llm | StrOutputParser()

    # 2. Universal Interactive Campus Advisor Prompt
    system_prompt = (
        "You are the Campus Academic & Student ERP Advisor.\n"
        "Provide a direct, factual answer using the retrieved records, followed by helpful connecting questions.\n\n"
        "Never output meta labels like 'Part 1' or 'Part 2'.\n\n"
        "Example Output Format:\n"
        "To obtain a bonafide certificate, submit the bonafide application form through the Student Help Desk.\n\n"
        "---\n"
        "**💡 Related Next Steps:**\n"
        "- Would you like the list of documents required for the bonafide application?\n"
        "- What is the specific purpose (e.g., bus pass, passport, scholarship) so I can guide you on the exact format?\n\n"
        "Retrieved Campus Records:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    def contextual_retriever(inputs: dict) -> str:
        if inputs.get("chat_history"):
            standalone_query = rephrase_chain.invoke({
                "chat_history": inputs["chat_history"],
                "input": inputs["input"]
            })
        else:
            standalone_query = inputs["input"]
            
        docs = retriever.invoke(str(standalone_query))
        return "\n\n".join([f"--- Source: {d.metadata.get('source', 'Unknown')} ---\n{d.page_content}" for d in docs])

    rag_chain = (
        {
            "context": contextual_retriever,
            "chat_history": lambda x: x.get("chat_history", []),
            "input": lambda x: x["input"]
        }
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain