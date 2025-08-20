# app.py

from flask import Flask, request, jsonify
import openai
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import traceback
import os

from dotenv import load_dotenv


load_dotenv('.env.local')

# init flask
app = Flask(__name__)

# Session
app.secret_key = os.urandom(24)

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response


# Init openAI client
client = openai.OpenAI(
    api_key=os.getenv("openAI_API_Key")
)

# Load embeddings data
embeddings_df = pd.read_csv('SentenceTransformerEmbedding.csv')
texts = embeddings_df['content'].values
titles = embeddings_df['title'].values
urls = embeddings_df['url'].values

# Create a TF-IDF vectorizer and fit it on the texts
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(texts)

# RAG fusion
def generate_similar_queries(prompt, num_variations=3):
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "Generate alternative search queries that mean the same as the user’s input."},
            {"role": "user", "content": f"Original Query: {prompt}"}
        ],
        temperature=0.7
    )
    return [choice.message.content for choice in response.choices]


# Implement MMR for diverse document selection
def mmr_selection(top_indices, doc_embeddings, question_embedding, k, diversity=0.7):
    selected = []
    candidate_indices = set(top_indices)

    while len(selected) < k and candidate_indices:
        if not selected:
            best = max(candidate_indices,
                       key=lambda idx: cosine_similarity([doc_embeddings[idx]], [question_embedding])[0][0])
        else:
            best = max(
                candidate_indices,
                key=lambda idx: diversity * cosine_similarity([doc_embeddings[idx]], [question_embedding])[0][0] -
                                (1 - diversity) * max(
                    cosine_similarity([doc_embeddings[idx]], [doc_embeddings[i]])[0][0] for i in selected
                )
            )
        selected.append(best)
        candidate_indices.remove(best)

    return selected


def find_most_relevant_context(question, k=3):
    # Generate alternative queries
    alt_queries = generate_similar_queries(question)
    all_queries = [question] + alt_queries  # Include the original query

    # Convert all queries into embeddings and retrieve matches
    question_vector = vectorizer.transform(all_queries)
    similarities = cosine_similarity(question_vector, tfidf_matrix).mean(axis=0)

    # Get the top k most relevant results (fetching extra for MMR)
    top_k_indices = similarities.argsort()[-(k * 2):][::-1]  # Fetch extra documents for diversity

    # Apply MMR selection
    selected_indices = mmr_selection(top_k_indices, tfidf_matrix.toarray(), question_vector.toarray()[0], k)

    # Retrieve contexts
    selected_texts = [f"{titles[i]}: {texts[i]}" for i in selected_indices]

    return selected_texts


@app.route('/api/search', methods=['POST'])
def search():
    try:
        data = request.json
        if not data:
            print("Error: No JSON payload received")
            return jsonify({"error": "No JSON payload received"}), 400

        question = data.get('query', '').strip()
        if not question:
            print("Error: Query is missing")
            return jsonify({"error": "Query is required"}), 400

        history = data.get('chat_history', [])  # Get history from frontend request
        print("Current chat history:", history)  # Debugging line

        k = 3

        # Find the most relevant contexts
        relevant_contexts = find_most_relevant_context(question, k)
        context = " ".join(relevant_contexts)

        # If history exceeds 5 entries, summarize the conversation
        if len(history) > 5:
            summary_prompt = "\n".join([f"Q: {qa['question']}\nA: {qa['response']}" for qa in history])
            summary_prompt += "\nSummarize this conversation briefly."

            summary_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": "Summarize the following chat history:"},
                          {"role": "user", "content": summary_prompt}]
            )
            history = [{"question": "Summary", "response": summary_response.choices[0].message.content}]

        # Construct the chat history for OpenAI
        # Improved system prompt
        messages = [
            {"role": "system",
             "content": "You are a website assistant. Act as though you are an employee for the website. Maintain conversation history and answer based on past interactions. Provide a link to the most relevent source when applicable, do not say that you cannot find a link. Do not say the words based on our previous conversation."}
        ]

        # Ensure chat history is correct
        for qa in history:
            messages.append({"role": "user", "content": qa["question"]})
            messages.append({"role": "assistant", "content": qa["response"]})

        # Add the new user question after chat history
        messages.append({
            "role": "user",
            "content": (
                    "We have been having a conversation. Here is our past discussion:\n\n" +
                    "\n".join([f"User: {qa['question']}\nAI: {qa['response']}" for qa in history]) +
                    f"\n\nNow, based on our past conversation and the following context: '{context}', answer my next question: {question}."
            )
        })

        # Send the request to OpenAI
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )

        response = completion.choices[0].message.content

        # Store the new Q/A pair, keeping a maximum of 5 entries
        history.append({"question": question, "response": response})
        if len(history) > 5:
            history.pop(0)  # Remove the oldest entry

        print(f"OpenAI response: {response}")

        return jsonify({"results": [{"snippet": response}], "chat_history": history})

    except Exception as e:
        print("Unhandled exception occurred:")
        traceback.print_exc()  # Log the complete traceback
        return jsonify({"error": f"Unhandled exception: {str(e)}"}), 500


    except Exception as e:
        print("Unhandled exception occurred:")
        traceback.print_exc()  # Log the complete traceback
        return jsonify({"error": f"Unhandled exception: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(debug=True)