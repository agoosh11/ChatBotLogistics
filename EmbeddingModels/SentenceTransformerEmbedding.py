from sentence_transformers import SentenceTransformer
import psycopg2

# init Sentence Transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# connect to the PostgreSQL
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# fetch the data to embed from PostgreSQL
cur.execute("SELECT id, content FROM scrapedDataTable1")
rows = cur.fetchall()

# generate embeddings and store them back in PostgreSQL
for row in rows:
    doc_id, content = row

    # generate embedding using the Sentence Transformer model
    embedding = model.encode(content).tolist()  # convert to list for storage in PostgreSQL

    # update the row in PostgreSQL with the generated embedding
    cur.execute(
        "UPDATE scrapedDataTable1 SET embedding = %s WHERE id = %s",
        (embedding, doc_id)
    )

# commit the changes and close the connection
conn.commit()
cur.close()
conn.close()

print("Embeddings have been successfully generated and stored.")
