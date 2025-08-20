import openai
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import traceback
import os
from dotenv import load_dotenv

load_dotenv('.env.local')

# Init openAI client
client = openai.OpenAI(
    api_key=os.getenv("openAI_API_Key")
)

print("Loading embeddings data...")
# Load embeddings data
embeddings_df = pd.read_csv(r'csv\newcsv\pageWithBGE.csv')
texts = embeddings_df['content'].values
titles = embeddings_df['title'].values
urls = embeddings_df['url'].values

# Create a TF-IDF vectorizer and fit it on the texts
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(texts)
print("Embeddings loaded and vectorized.")

# RAG fusion - Improved query generation
def generate_similar_queries(prompt, num_variations=3):
    print("Generating alternative queries...")
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": f"Generate exactly {num_variations} alternative search queries that would retrieve similar information as the original query. Make each query distinct but semantically similar. Output only the queries, one per line, with no numbering or prefixes."},
            {"role": "user", "content": f"Original Query: {prompt}"}
        ],
        temperature=0.8,
        max_tokens=150
    )
    # Process response to ensure we get exactly num_variations queries
    variations = response.choices[0].message.content.strip().split('\n')
    variations = [v for v in variations if v and not v.isspace()][:num_variations]
    
    # If we got fewer than requested, pad with slight variations
    while len(variations) < num_variations:
        variations.append(prompt)
        
    return variations

# Implement MMR for diverse document selection
def mmr_selection(top_indices, doc_embeddings, question_embedding, k, diversity=0.5):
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

def find_most_relevant_context(question, k=21):
    print("Finding relevant contexts...")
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
    selected_urls = [urls[i] for i in selected_indices]
    
    # Print retrieved sources for transparency
    print("Retrieved sources:")
    for i, idx in enumerate(selected_indices):
        print(f"{i+1}. {titles[idx]} - {urls[idx]}")
        
    return selected_texts, selected_urls

# New function to detect procedural questions
def is_procedural_question(question):
    """Detect if question is asking for steps or a procedure"""
    procedural_indicators = ['how to', 'steps to', 'procedure', 'tutorial', 'guide me', 'instructions']
    return any(indicator in question.lower() for indicator in procedural_indicators)

def chat_with_assistant():
    history = []  # Initialize empty chat history
    
    print("Welcome to the console chat assistant!")
    print("Type 'exit', 'quit', or 'bye' to end the conversation.")
    
    while True:
        # Get user question
        question = input("\nYour question: ").strip()
        
        # Check for exit commands
        if question.lower() in ['exit', 'quit', 'bye']:
            print("Goodbye!")
            break
            
        try:
            # Find the most relevant contexts
            relevant_contexts, relevant_urls = find_most_relevant_context(question)
            context_with_urls = []
            
            # Combine text with its source URL
            for i, (context, url) in enumerate(zip(relevant_contexts, relevant_urls)):
                context_with_urls.append(f"{context}\nSource: {url}")
            
            context = "\n\n".join(context_with_urls)
            
            # If history exceeds 5 entries, summarize the conversation
            if len(history) > 5:
                print("Summarizing conversation history...")
                summary_prompt = "\n".join([f"User: {qa['question']}\nAssistant: {qa['response']}" for qa in history])
                
                summary_response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Create a concise summary of this conversation history that captures:\n"
                                                     "- The main topics discussed\n"
                                                     "- Any specific information or settings the user shared\n"
                                                     "- Key questions that were answered\n"
                                                     "Keep it under 100 words."},
                        {"role": "user", "content": summary_prompt}
                    ]
                )
                summary = summary_response.choices[0].message.content
                print(f"History summary: {summary}")
                history = [{"question": "Summary", "response": summary}]

            # Determine appropriate system content based on question type
            if is_procedural_question(question):
                system_content = ("You are a website chatbot. Answer the question to the best of your abilities based on the provided context and conversation history.Be sure that the response is relevant to the question asked. ")
            else:
                system_content = ("You are a website chatbot. Answer the question to the best of your abilities based on the provided context and conversation history.Be sure that the response is relevant to the question asked. ")

            # Construct the chat history for OpenAI - removing redundancy
            messages = [{"role": "system", "content": system_content}]

            # Add chat history directly as messages
            for qa in history:
                messages.append({"role": "user", "content": qa["question"]})
                messages.append({"role": "assistant", "content": qa["response"]})

            # Add context and new question with improved structure
            messages.append({
                "role": "user", 
                "content": (
                    f"Question: {question}\n\n"
                    f"Relevant documentation to use when answering:\n"
                    f"{context}\n\n"
                    "Base your answer primarily on the provided documentation. If the documentation doesn't contain the answer, "
                    "clearly state that at the end of your response."
                )
            })

            print("Generating response...")
            # Send the request to OpenAI
            completion = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )

            response = completion.choices[0].message.content

            # Store the new Q/A pair
            history.append({"question": question, "response": response})
            if len(history) > 5:
                history.pop(0)  # Remove the oldest entry

            # Print the response
            print("\nAssistant:", response)

        except Exception as e:
            print(f"Error occurred: {str(e)}")
            traceback.print_exc()

if __name__ == '__main__':
    chat_with_assistant()