import psycopg2
import nltk
from sentence_transformers import SentenceTransformer

# Connect to postgres
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# create the table if it doesn't exist, including url and title
cur.execute("""
    CREATE TABLE IF NOT EXISTS rec_onlywithbge (
        id SERIAL PRIMARY KEY,
        url TEXT,
        title TEXT,
        content TEXT,
        embedding VECTOR(384)
    );
""")
conn.commit()

# fetch the url, title, and content from your original dataset
cur.execute("SELECT id, url, title, content FROM scrapeddatatable1;")
rows = cur.fetchall()

# Function to recursively split content into chunks of max 500 tokens
def recursive_token_splitting(text, max_tokens=500):
    words = text.split()
    if len(words) <= max_tokens:
        return [text]
    
    # Split the text roughly in half for recursive processing
    mid = len(words) // 2
    first_half = ' '.join(words[:mid])
    second_half = ' '.join(words[mid:])
    
    # Recursively process each half
    return recursive_token_splitting(first_half, max_tokens) + recursive_token_splitting(second_half, max_tokens)

# Process each row from the original dataset
for row in rows:
    original_id, url, title, content = row
    
    # Apply recursive token splitting with 500 token limit
    chunks = recursive_token_splitting(content, 500)
    
    # Insert chunks into the new table with url and title
    for chunk in chunks:
        cur.execute("""
            INSERT INTO rec_onlywithbge (url, title, content, embedding)
            VALUES (%s, %s, %s, NULL);
        """, (url, title, chunk))
    
    conn.commit()

# Close the database connection
cur.close()
conn.close()

print("Content has been chunked using recursive splitting with 500 token limit and inserted into the table.")