import psycopg2
import json  # For handling JSON data
import nltk
from nltk.tokenize import sent_tokenize
import spacy
from sentence_transformers import SentenceTransformer

# load SpaCy for clause parsing
nlp = spacy.load("en_core_web_sm")

# initialize the SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# connect to PostgreSQL
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# create the table for proposition chunking if it doesn't exist
cur.execute("""
    CREATE TABLE IF NOT EXISTS Proposition_chunking (
        id SERIAL PRIMARY KEY,
        url TEXT,
        title TEXT,
        content JSONB,
        embeddings JSONB
    );
""")
conn.commit()

# fetch the url, title, and content from your original dataset
cur.execute("SELECT id, url, title, content FROM scrapeddatatable1;")
rows = cur.fetchall()

# function to extract propositions using SpaCy
def extract_propositions(text):
    doc = nlp(text)
    propositions = []
    for sent in doc.sents:
        for token in sent:
            if token.dep_ in ("ROOT", "conj", "subord"):
                proposition = " ".join([child.text for child in token.subtree])
                propositions.append(proposition)
    return propositions

# process each row from the original dataset
for row in rows:
    original_id, url, title, content = row

    # Step 1: tokenize content into sentences
    sentences = sent_tokenize(content)

    # Step 2: extract propositions from each sentence
    propositions = []
    embeddings = []
    for sentence in sentences:
        sentence_propositions = extract_propositions(sentence)
        propositions.extend(sentence_propositions)

        # calculate embeddings for the propositions
        embeddings.extend([model.encode([p])[0].tolist() for p in sentence_propositions])

    # Step 3: insert all propositions and embeddings into the database as one row
    cur.execute("""
        INSERT INTO Proposition_chunking (url, title, content, embeddings)
        VALUES (%s, %s, %s, %s);
    """, (url, title, json.dumps(propositions), json.dumps(embeddings)))

    conn.commit()

# Close the database connection
cur.close()
conn.close()

print("Content has been propositionally chunked and stored into one row per original content chunk.")
