from gensim.models import Word2Vec
import psycopg2
import nltk
from nltk.tokenize import word_tokenize
import os

nltk.download('punkt_tab')

nltk.data.path.append("C:/Users/ashre/nltk_data")

# connect to postgres
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# get data from table
cur.execute("SELECT content FROM scrapedDataTable1")
rows = cur.fetchall()
conn.close()

# prepare data for training the Word2Vec model
documents = [word_tokenize(content[0].lower()) for content in rows]

# train the model
word2vec_model = Word2Vec(sentences=documents, vector_size=384, window=5, min_count=2, workers=4)  # Customize parameters as needed

model_path = "C:/Users/ashre/Desktop/pgAdmin4/word2vec_model.model"
word2vec_model.save(model_path)
print(f"Word2Vec model saved to {model_path}")
