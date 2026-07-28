import os
import uuid

import fitz
import psycopg2

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI


# ---------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(
    title="AI Research & Knowledge Assistant"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ---------------------------------------------------
# DATABASE
# ---------------------------------------------------

def get_connection():
    return psycopg2.connect(DATABASE_URL)


# ---------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------

class QuestionRequest(BaseModel):
    question: str
    session_id: str = "default"


class SearchRequest(BaseModel):
    query: str


class DocumentRequest(BaseModel):
    document_id: int


class CompareRequest(BaseModel):
    document_ids: list[int]


# ---------------------------------------------------
# OPENAI EMBEDDINGS
# ---------------------------------------------------

def create_embedding(text):

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


# ---------------------------------------------------
# PDF PROCESSING
# ---------------------------------------------------

def split_text(text, chunk_size=1000, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def extract_pdf(file_path):

    pdf = fitz.open(file_path)

    chunks = []

    for page_number, page in enumerate(pdf):

        text = page.get_text("text").strip()

        if not text:
            continue

        page_chunks = split_text(text)

        for chunk in page_chunks:

            chunks.append({
                "page": page_number + 1,
                "text": chunk
            })

    total_pages = len(pdf)

    pdf.close()

    return chunks, total_pages


# ---------------------------------------------------
# SIMPLE DOCUMENT CLASSIFICATION
# Replace this later with TensorFlow model
# ---------------------------------------------------

def classify_document(text):

    text = text.lower()

    categories = {
        "Artificial Intelligence": [
            "artificial intelligence",
            "intelligent system"
        ],

        "Machine Learning": [
            "machine learning",
            "training model",
            "supervised learning"
        ],

        "Computer Vision": [
            "computer vision",
            "image classification",
            "object detection",
            "cnn"
        ],

        "Natural Language Processing": [
            "natural language processing",
            "nlp",
            "language model"
        ],

        "Robotics": [
            "robot",
            "robotics",
            "autonomous robot"
        ],

        "Cyber Security": [
            "cyber security",
            "cybersecurity",
            "malware",
            "network security"
        ],

        "Cloud Computing": [
            "cloud computing",
            "cloud infrastructure",
            "aws",
            "azure"
        ]
    }

    best_category = "Artificial Intelligence"
    best_score = 0

    for category, words in categories.items():

        score = 0

        for word in words:
            score += text.count(word)

        if score > best_score:

            best_score = score
            best_category = category

    return best_category


# ---------------------------------------------------
# SEMANTIC SEARCH
# ---------------------------------------------------

def semantic_search(query, limit=4):

    query_embedding = create_embedding(query)

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            d.document_name,
            c.page_number,
            c.chunk_text,
            c.embedding <=> %s::vector AS distance
        FROM document_chunks c
        JOIN documents d
        ON d.id = c.document_id

        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
        """,
        (
            query_embedding,
            query_embedding,
            limit
        )
    )

    results = cursor.fetchall()

    cursor.close()
    conn.close()

    return results


# ---------------------------------------------------
# HOME
# ---------------------------------------------------

@app.get("/")
def home():

    return {
        "message":
        "AI Research & Knowledge Assistant is running"
    }


# ---------------------------------------------------
# UPLOAD DOCUMENT
# ---------------------------------------------------

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF documents are allowed"
        )

    unique_name = (
        str(uuid.uuid4()) +
        "_" +
        file.filename
    )

    file_path = os.path.join(
        UPLOAD_FOLDER,
        unique_name
    )

    content = await file.read()

    with open(file_path, "wb") as f:
        f.write(content)

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            INSERT INTO documents
            (
                document_name,
                file_path,
                processing_status
            )
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (
                file.filename,
                file_path,
                "PROCESSING"
            )
        )

        document_id = cursor.fetchone()[0]

        conn.commit()

        chunks, total_pages = extract_pdf(
            file_path
        )

        if not chunks:

            raise Exception(
                "No readable text found in PDF"
            )

        complete_text = " ".join(
            chunk["text"]
            for chunk in chunks
        )

        category = classify_document(
            complete_text
        )

        for chunk in chunks:

            embedding = create_embedding(
                chunk["text"]
            )

            cursor.execute(
                """
                INSERT INTO document_chunks
                (
                    document_id,
                    page_number,
                    chunk_text,
                    embedding
                )
                VALUES
                (
                    %s,
                    %s,
                    %s,
                    %s
                )
                """,
                (
                    document_id,
                    chunk["page"],
                    chunk["text"],
                    embedding
                )
            )

        cursor.execute(
            """
            UPDATE documents

            SET
                total_pages = %s,
                total_chunks = %s,
                processing_status = %s,
                category = %s

            WHERE id = %s
            """,
            (
                total_pages,
                len(chunks),
                "PROCESSED",
                category,
                document_id
            )
        )

        cursor.execute(
            """
            INSERT INTO analytics
            (document_id, action)

            VALUES (%s, %s)
            """,
            (
                document_id,
                "UPLOAD"
            )
        )

        conn.commit()

        return {
            "message":
            "Document processed successfully",

            "document_id":
            document_id,

            "document":
            file.filename,

            "pages":
            total_pages,

            "chunks":
            len(chunks),

            "category":
            category,

            "status":
            "PROCESSED"
        }

    except Exception as error:

        conn.rollback()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        cursor.close()
        conn.close()


# ---------------------------------------------------
# LIST DOCUMENTS
# ---------------------------------------------------

@app.get("/documents")
def get_documents():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            id,
            document_name,
            upload_time,
            total_pages,
            total_chunks,
            processing_status,
            category

        FROM documents

        ORDER BY upload_time DESC
        """
    )

    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    documents = []

    for row in rows:

        documents.append({
            "id": row[0],
            "name": row[1],
            "upload_time": str(row[2]),
            "pages": row[3],
            "chunks": row[4],
            "status": row[5],
            "category": row[6]
        })

    return documents


# ---------------------------------------------------
# DELETE DOCUMENT
# ---------------------------------------------------

@app.delete("/documents/{document_id}")
def delete_document(document_id: int):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT file_path
        FROM documents
        WHERE id = %s
        """,
        (document_id,)
    )

    result = cursor.fetchone()

    if not result:

        cursor.close()
        conn.close()

        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    file_path = result[0]

    cursor.execute(
        """
        DELETE FROM documents
        WHERE id = %s
        """,
        (document_id,)
    )

    conn.commit()

    cursor.close()
    conn.close()

    if file_path and os.path.exists(file_path):
        os.remove(file_path)

    return {
        "message":
        "Document deleted successfully"
    }


# ---------------------------------------------------
# SEARCH
# ---------------------------------------------------

@app.post("/search")
def search(request: SearchRequest):

    results = semantic_search(
        request.query
    )

    output = []

    for result in results:

        output.append({
            "document": result[0],
            "page": result[1],
            "text": result[2],
            "similarity":
                round(1 - float(result[3]), 4)
        })

    return {
        "query": request.query,
        "results": output
    }


# ---------------------------------------------------
# RAG QUESTION ANSWERING
# ---------------------------------------------------

@app.post("/ask")
def ask_question(
    request: QuestionRequest
):

    results = semantic_search(
        request.question
    )

    if not results:

        return {
            "answer":
            "I cannot determine the answer "
            "from the provided documents.",

            "sources": []
        }

    context = ""

    sources = []

    for result in results:

        document = result[0]
        page = result[1]
        text = result[2]

        context += f"""
SOURCE DOCUMENT: {document}
PAGE: {page}

{text}

"""

        sources.append({
            "document": document,
            "page": page
        })

    # Get previous conversation
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT question, answer

        FROM conversations

        WHERE session_id = %s

        ORDER BY created_at DESC

        LIMIT 5
        """,
        (request.session_id,)
    )

    history_rows = cursor.fetchall()

    history = ""

    for question, answer in reversed(
        history_rows
    ):

        history += (
            f"User: {question}\n"
            f"Assistant: {answer}\n"
        )

    prompt = f"""
You are an AI Research and Knowledge Assistant.

Use ONLY the retrieved document context
to answer the question.

Do not use outside knowledge.

If the context does not contain the answer,
say exactly:

"I cannot determine the answer from the
provided documents."

Include document names and page numbers
when explaining the answer.

PREVIOUS CONVERSATION:

{history}

RETRIEVED DOCUMENT CONTEXT:

{context}

QUESTION:

{request.question}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",

        temperature=0,

        messages=[
            {
                "role": "system",
                "content":
                "Answer questions only using "
                "the supplied document context."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = (
        response
        .choices[0]
        .message
        .content
    )

    cursor.execute(
        """
        INSERT INTO conversations
        (
            session_id,
            question,
            answer
        )

        VALUES (%s, %s, %s)
        """,
        (
            request.session_id,
            request.question,
            answer
        )
    )

    cursor.execute(
        """
        INSERT INTO analytics(action)
        VALUES ('QUESTION')
        """
    )

    conn.commit()

    cursor.close()
    conn.close()

    # Remove duplicate citations
    unique_sources = []

    for source in sources:

        if source not in unique_sources:
            unique_sources.append(source)

    return {
        "answer": answer,
        "sources": unique_sources,
        "retrieved_context": [
            {
                "document": row[0],
                "page": row[1],
                "text": row[2]
            }
            for row in results
        ]
    }


# ---------------------------------------------------
# SUMMARIZE
# ---------------------------------------------------

@app.post("/summarize")
def summarize_document(
    request: DocumentRequest
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT document_name

        FROM documents

        WHERE id = %s
        """,
        (request.document_id,)
    )

    document = cursor.fetchone()

    if not document:

        cursor.close()
        conn.close()

        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    cursor.execute(
        """
        SELECT chunk_text

        FROM document_chunks

        WHERE document_id = %s

        ORDER BY page_number, id
        """,
        (request.document_id,)
    )

    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    text = "\n".join(
        row[0]
        for row in rows
    )

    # Keep request manageable for simple version
    text = text[:50000]

    prompt = f"""
Summarize the following technical document.

Return these sections:

1. Executive Summary
2. Technical Summary
3. Bullet Point Summary
4. Key Takeaways

DOCUMENT:

{text}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
        "document": document[0],

        "summary":
        response.choices[0].message.content
    }


# ---------------------------------------------------
# COMPARE DOCUMENTS
# ---------------------------------------------------

@app.post("/compare")
def compare_documents(
    request: CompareRequest
):

    if len(request.document_ids) < 2:

        raise HTTPException(
            status_code=400,
            detail="Select at least two documents"
        )

    conn = get_connection()
    cursor = conn.cursor()

    documents_text = ""

    for document_id in request.document_ids:

        cursor.execute(
            """
            SELECT document_name
            FROM documents
            WHERE id = %s
            """,
            (document_id,)
        )

        document = cursor.fetchone()

        if not document:
            continue

        cursor.execute(
            """
            SELECT chunk_text

            FROM document_chunks

            WHERE document_id = %s

            ORDER BY page_number, id
            """,
            (document_id,)
        )

        rows = cursor.fetchall()

        text = "\n".join(
            row[0]
            for row in rows
        )

        documents_text += f"""

DOCUMENT:
{document[0]}

{text[:25000]}

"""

    cursor.close()
    conn.close()

    prompt = f"""
Compare the provided documents using only
their contents.

Explain:

1. Main topic
2. Methodology
3. Similarities
4. Differences
5. Advantages
6. Limitations
7. Conclusions

DOCUMENTS:

{documents_text}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",

        temperature=0,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
        "comparison":
        response.choices[0].message.content
    }


# ---------------------------------------------------
# ANALYTICS
# ---------------------------------------------------

@app.get("/analytics")
def analytics():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM documents"
    )

    total_documents = cursor.fetchone()[0]

    cursor.execute(
        "SELECT COUNT(*) FROM document_chunks"
    )

    total_chunks = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM conversations
        """
    )

    questions = cursor.fetchone()[0]

    cursor.close()
    conn.close()

    return {
        "total_documents": total_documents,
        "total_chunks": total_chunks,
        "total_embeddings": total_chunks,
        "questions_answered": questions
    }