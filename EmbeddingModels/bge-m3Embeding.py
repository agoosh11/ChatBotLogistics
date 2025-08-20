from FlagEmbedding import BGEM3FlagModel
import psycopg2

# Initialize BGE-M3 model
model = BGEM3FlagModel('BAAI/bge-small-en-v1.5', use_fp16=True)  # use_fp16=True speeds up computation with slight performance degradation

# Connect to the postgres
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# Fetch the data to embed from postgres
cur.execute("SELECT id, content FROM rec_onlywithbge")
rows = cur.fetchall()

# Generate embeddings and store them back in postgres
for row in rows:
    doc_id, content = row

    # Generate embedding using the BGE-M3 model
    # Extract dense vectors from the model's output
    embedding = model.encode([content], 
                            batch_size=1)['dense_vecs'][0].tolist()  # Convert to list for storage in PostgreSQL

    # Update the row in PostgreSQL with the generated embedding
    cur.execute(
        "UPDATE rec_onlywithbge SET embedding = %s WHERE id = %s",
        (embedding, doc_id)
    )

# Commit the changes and close the connection
conn.commit()
cur.close()
conn.close()

print("Embeddings have been successfully generated and stored using BGE-M3 model.")