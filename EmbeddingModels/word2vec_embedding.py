from gensim.models import Word2Vec
import psycopg2
import numpy as np
import nltk
from nltk.tokenize import word_tokenize


nltk.download('punkt')

# load the trained Word2Vec model
model_path = "C:\\Users\\ashre\\Desktop\\pgAdmin4\\word2vec_model.model"
word2vec_model = Word2Vec.load(model_path)

# connect to postgres
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# fetch the data to embed from postgres
cur.execute("SELECT id, content FROM word2vec_embedding")
rows = cur.fetchall()


for row in rows:
    doc_id, content = row
    
    # tokenize the content
    words = word_tokenize(content.lower())
    word_vectors = []
    
    # gather word vectors for words in the content
    for word in words:
        if word in word2vec_model.wv:  # only use words in the vocabulary
            word_vectors.append(word2vec_model.wv[word])
    
    if word_vectors:
        # compute document embedding by averaging word vectors
        embedding = np.mean(word_vectors, axis=0).tolist()
    else:
        embedding = None

    # update the row in PostgreSQL with the generated embedding
    cur.execute(
        "UPDATE word2vec_embedding SET embedding = %s WHERE id = %s",
        (embedding, doc_id)
    )

# Commit the changes and close the connection
conn.commit()
cur.close()
conn.close()

print("Embeddings have been successfully generated and stored.")
