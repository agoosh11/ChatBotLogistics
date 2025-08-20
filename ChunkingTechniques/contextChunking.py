import psycopg2
import json
import argparse
from langchain_openai import ChatOpenAI 
from langchain.schema import HumanMessage, SystemMessage

# Initialize argument parser
parser = argparse.ArgumentParser(description="Process scraped data with summaries and chunking.")
parser.add_argument('-k', '--keys', type=str, default="keys.json", help='File containing API secret keys')
args = parser.parse_args()

# Load API keys from JSON file and validate
try:
    with open(args.keys, 'r') as key_file:
        keys = json.load(key_file)
    openai = keys.get("openai")
    if not openai:
        raise ValueError("OpenAI API key not found in keys.json")
except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
    print(f"Error loading API key: {str(e)}")
    exit(1)

# init LangChain's ChatOpenAI model
try:
    llm = ChatOpenAI(
        model="gpt-4",  
        temperature=0.7,
        api_key=openai 
    )
except Exception as e:
    print(f"Error initializing ChatOpenAI: {str(e)}")
    exit(1)

# connect to postgres
conn = psycopg2.connect(
    host="localhost",
    database="postgres",
    user="postgres",
    password="@Kaji86",
    port=5433
)
cur = conn.cursor()

# create the table if it doesn't exist with the specified structure
cur.execute("""
    CREATE TABLE IF NOT EXISTS content_chunks_with_summaries (
        id SERIAL PRIMARY KEY,
        url TEXT,
        title TEXT,
        content TEXT,
        embedding VECTOR(384)
    );
""")
conn.commit()

# function to generate summary using LangChain
def generate_summary(text):
    messages = [
        SystemMessage(content="Summarize the following text in around 200 words. sum 3rd "),
        HumanMessage(content=text)
    ]
    response = llm.invoke(messages)
    return response.content.strip() if response else ""

# function to split content into chunks of approximately 300 tokens
def split_into_chunks(text, chunk_size=300):
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size):
        chunk = ' '.join(words[i:i + chunk_size])
        chunks.append(chunk)
    
    return chunks

# fetch data from source table
cur.execute("SELECT id, url, title, content FROM scrapeddatatable1;")
rows = cur.fetchall()

# process each row
for row in rows:
    original_id, url, title, content = row
    
    # generate summary for the original content
    summary = generate_summary(content)
    
    # split content into ~300 token chunks
    content_chunks = split_into_chunks(content)
    
    # For each chunk, combine it with the summary and store
    for chunk in content_chunks:
        # Combine chunk with summary to create ~500 token content
        combined_content = f"{chunk}\n\nSummary of Original Content:\n{summary}"
        
        # Insert into database with NULL embedding (to be computed later)
        cur.execute("""
            INSERT INTO content_chunks_with_summaries 
            (url, title, content, embedding)
            VALUES (%s, %s, %s, NULL);
        """, (url, title, combined_content))
    
    conn.commit()

# Close the connection
cur.close()
conn.close()

print("Content has been processed and stored with summaries.")