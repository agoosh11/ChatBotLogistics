import torch
from transformers import pipeline, AutoTokenizer
from datasets import Dataset
import psycopg2
import multiprocessing

torch.cuda.set_per_process_memory_fraction(0.3, device=0)

# load tokenizer & summarizer
tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=0)

num_cores = 1  # run sequentially to debug

def chunk_text_by_words(text, max_words=300):
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

def generate_summary(texts):
    print(f"Generating summary for {len(texts)} texts...")
    summaries = []
    
    for text in texts:
        if not text.strip():
            print("Warning: Empty input text.")
            summaries.append([])
            continue

        chunks = chunk_text_by_words(text, max_words=500)
        chunk_summaries = []
        
        for chunk in chunks:
            chunk_words = len(chunk.split())
            max_len = min(100, int(chunk_words * 0.6))
            min_len = max(20, int(max_len * 0.8))

            if min_len >= max_len:
                min_len = max_len - 10  

            try:
                summary = summarizer(chunk, max_length=max_len, min_length=min_len, do_sample=False, batch_size=1)
                chunk_summaries.append(summary[0]['summary_text'])
                print("Summary generated.")

                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Error summarizing chunk: {e}")
                chunk_summaries.append("")

        summaries.append(chunk_summaries)
    return summaries

def fetch_content_from_db():
    try:
        conn = psycopg2.connect(
            host="localhost",
            database="postgres",
            user="postgres",
            password="@Kaji86",
            port=5433
        )
        cur = conn.cursor()
        cur.execute("SELECT id, url, title, content FROM scrapeddatatable1 ORDER BY id ASC")
        rows = cur.fetchall()
        cur.close()
        conn.close()
        print(f"Fetched {len(rows)} rows from the database.")
        return rows
    except Exception as e:
        print(f"Database fetch error: {e}")
        exit(1)

def process_row(batch):
    print(f"Processing batch with {len(batch['content'])} rows...")
    processed_chunks = []
    summaries = generate_summary(batch['content'])

    for url, title, content, summary in zip(batch['url'], batch['title'], batch['content'], summaries):
        full_summary_text = " ".join(summary)
        chunks = chunk_text_by_words(content, max_words=300)

        for chunk in chunks:
            final_chunk = chunk + ". " + full_summary_text
            processed_chunks.append({
                'url': url,
                'title': title,
                'content': final_chunk
            })

    torch.cuda.empty_cache()
    return {'content': processed_chunks}

def insert_chunks_into_db(processed_chunks):
    try:
        conn = psycopg2.connect(
            host="localhost",
            database="postgres",
            user="postgres",
            password="@Kaji86",
            port=5433
        )
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cbcFbart (
                id SERIAL PRIMARY KEY,
                url TEXT,
                title TEXT,
                content TEXT,
                embedding TEXT DEFAULT NULL
            )
        """)
        for chunk in processed_chunks:
            cur.execute("""
                INSERT INTO cbcFbart (url, title, content)
                VALUES (%s, %s, %s)
            """, (chunk['url'], chunk['title'], chunk['content']))

        conn.commit()
        cur.close()
        conn.close()
        print("Chunks inserted into cbcFbart table successfully.")
    except Exception as e:
        print(f"Database insert error: {e}")
        exit(1)

if __name__ == "__main__":
    rows = fetch_content_from_db()
    dataset = Dataset.from_dict({
        'id': [row[0] for row in rows],
        'url': [row[1] for row in rows],
        'title': [row[2] for row in rows],
        'content': [row[3] for row in rows]
    })

    print("Starting text processing...")

    processed_dataset = dataset.map(process_row, batched=True, num_proc=num_cores, remove_columns=['id'])

    processed_chunks = [chunk for sublist in processed_dataset['content'] for chunk in sublist]

    print(f"Processing complete! {len(processed_chunks)} chunks generated.")

    insert_chunks_into_db(processed_chunks)
