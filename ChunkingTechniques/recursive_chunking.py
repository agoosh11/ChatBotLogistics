import psycopg2
import nltk
from sklearn.cluster import DBSCAN
import numpy as np
from sentence_transformers import SentenceTransformer

# Init the embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# connect to postgres
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# Create the table if it doesn't exist
cur.execute("""
    CREATE TABLE IF NOT EXISTS Recursive_chunking_Sentence_Transformer (
        id SERIAL PRIMARY KEY,
        url TEXT,
        title TEXT,
        content TEXT,
        embedding VECTOR(384)
    );
""")
conn.commit()

# Fetch the data from the original dataset
cur.execute("SELECT id, url, title, content FROM scrapeddatatable1;")  # Adjust table name
rows = cur.fetchall()

# split into 300 token chunks
def split_into_token_chunks(text, chunk_size=300):
    words = text.split()  # Split the text into words
    return [' '.join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

# apply semantic chunking recursively when a chunk exceeds 300 tokens
def apply_semantic_chunking(chunk, max_tokens=300):
    sentences = nltk.sent_tokenize(chunk)  # tokenize into sentences
    embeddings = model.encode(sentences)   # get sentence embeddings
    clustering = DBSCAN(eps=0.5, min_samples=2, metric='cosine').fit(embeddings)  # Cluster similar sentences
    
    # group sentences into chunks based on clusters
    chunked_sentences = {}
    for i, label in enumerate(clustering.labels_):
        if label not in chunked_sentences:
            chunked_sentences[label] = []
        chunked_sentences[label].append(sentences[i])
    
    # reassemble the sentences into chunks and check token sizes
    semantic_chunks = []
    for cluster in chunked_sentences.values():
        cluster_text = ' '.join(cluster)
        token_count = len(cluster_text.split())
        if token_count > max_tokens:
            # If the chunk is still too big, split it further using token-based chunking
            semantic_chunks.extend(split_into_token_chunks(cluster_text, max_tokens))
        else:
            semantic_chunks.append(cluster_text)
    
    return semantic_chunks

# Process each row from the original dataset
for row in rows:
    original_id, url, title, content = row
    
    # peform semantic chunking
    token_chunks = apply_semantic_chunking(content)
    
    # check for chunks larger than 300 tokens 
    final_chunks = []
    for chunk in token_chunks:
        token_count = len(chunk.split())
        if token_count > 300:
            # apply semantic chunking for large chunks
            semantic_chunks = apply_semantic_chunking(chunk)
            # after semantic chunking, check again if any chunk exceeds the token limit
            for semantic_chunk in semantic_chunks:
                if len(semantic_chunk.split()) > 300:
                    final_chunks.extend(split_into_token_chunks(semantic_chunk))
                else:
                    final_chunks.append(semantic_chunk)
        else:
            final_chunks.append(chunk)
    
    # insert in new table
    for content in final_chunks:
        cur.execute("""
            INSERT INTO Recursive_chunking_Sentence_Transformer (url, title, content, embedding)
            VALUES (%s, %s, %s, NULL);
        """, (url, title, content))
    
    conn.commit()

# close the database connection
cur.close()
conn.close()

print("Content has been chunked and inserted into the new table with url and title.")
