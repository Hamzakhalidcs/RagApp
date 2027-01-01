import os 
import psycopg2
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key= os.getenv("GEMINI_API_KEY"))

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
}

raw_text = """
Annual leave policy: Employees are entitled to 20 days of annual leave per year, 
Sick Leave policy : Employees can take up to 10 days of paid sick leaves, 
Remote Work : Employees are allowed to work from home two days a week,
"""

chunks  = [c.strip() for c in raw_text.strip().split("\n") if c.strip()]

conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

for chunk in chunks:
    response = client.models.embed_content(
        model = "gemini-embedding-001",
        contents = chunk
    )
    embedding = response.embeddings[0].values

    cur.execute(
        "INSERT INTO policy_chunks (title, content, embedding) VALUES (%s, %s, %s)",
        ("Company Policy", chunk, embedding)   
    )

conn.commit()
cur.close()
conn.close()
print("✅ Data ingested successfully!")