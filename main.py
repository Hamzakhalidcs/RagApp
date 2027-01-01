import os
import psycopg2
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from openai import OpenAI
from dotenv import load_dotenv
from schemas import *
import httpx

http_client = httpx.Client(
    timeout = httpx.Timeout(30.0, connect=5.0) # 30 sec max
)

load_dotenv()

embed_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chat_client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout= 30.0,
    http_client=http_client
)

app = FastAPI()

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
}


def get_db_connection():
    return psycopg2.connect(**DB_CONFIG)

@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    # 1. Embed the question
    q_response = embed_client.models.embed_content(
        model="gemini-embedding-001",
        contents=request.question
    )
    query_embedding = q_response.embeddings[0].values

    # 2. Retrieve the 3 closest chunks
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, embedding <=> %s::vector AS distance
                FROM policy_chunks
                ORDER BY distance
                LIMIT 3;
                """,
                (query_embedding,)
            )
            results = cur.fetchall()

    context = "\n\n".join([row[0] for row in results])

    # 3. Generate answer
    system_prompt = (
        "You are a helpful company assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the answer is not in the context, say 'I do not know based on company policy.'"
    )

    chat_response = chat_client.chat.completions.create(
        model="gemini-flash-latest",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.question}"}
        ]
    )

    answer = chat_response.choices[0].message.content

    return {
        "question": request.question,
        "answer": answer,
        "sources": [row[0] for row in results]
    }