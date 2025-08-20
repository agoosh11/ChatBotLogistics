import os
import openai
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv


load_dotenv('.env.local')

# Init openAI client
client = openai.OpenAI(
    api_key=os.getenv("openAI_API_Key")
)

# Function to load embeddings and create a TF-IDF matrix
def load_embeddings(file_path):
    embeddings_df = pd.read_csv(file_path)
    texts = embeddings_df['content'].values
    titles = embeddings_df['title'].values
    urls = embeddings_df['url'].values

    # Create a TF-IDF vectorizer and fit it on the texts
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)

    return vectorizer, tfidf_matrix, titles, texts, urls

# Function to find the most relevant context
def find_most_relevant_context(question, vectorizer, tfidf_matrix, titles, texts, k=3):
    question_vector = vectorizer.transform([question])
    similarities = cosine_similarity(question_vector, tfidf_matrix)[0]
    top_k_indices = similarities.argsort()[-k:][::-1]
    selected_texts = [f"{titles[i]}: {texts[i]}" for i in top_k_indices]
    return " ".join(selected_texts)

# Function to generate an answer from OpenAI
def generate_answer(context, question):
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system",
             "content": "You are a helpful assistant. Act as though you understand the website and are helping customers who are asking questions about the site."},
            {
                "role": "user",
                "content": f"Based on the following context: '{context}', answer the question: {question} Please provide a link to the most relevant content."
            }
        ]
    )
    print(f"Completed Answer")
    return completion.choices[0].message.content

# Main function to process the questions
def process_questions(questions, embedding_files, output_csv, k=3):
    results = []

    # Load embeddings and TF-IDF models
    models = {}
    for file_path in embedding_files:
        models[file_path] = load_embeddings(file_path)

    # Process each question
    for question in questions:
        answers = []
        for file_path, (vectorizer, tfidf_matrix, titles, texts, urls) in models.items():
            context = find_most_relevant_context(question, vectorizer, tfidf_matrix, titles, texts, k)
            answer = generate_answer(context, question)
            answers.append(answer)

        # Append results in the format Question; Answer 1; Answer 2; Answer 3
        results.append([question] + answers)

    # Save results to a CSV file
    results_df = pd.DataFrame(results, columns=["Question", "Answer 1", "Answer 2", "Answer 3"])
    results_df.to_csv(output_csv, sep=';', index=False)
    print(f"Results saved to {output_csv}")
    return results

# Example usage
if __name__ == "__main__":
    # List of 100 questions for testing
    questions = [
        "What is HackerEarth?",
        "How do I participate in challenges?",
        "What programming languages are supported?",
        "Is there a fee for joining HackerEarth?",
        "How can I create a private hackathon?",
        "What are the benefits of HackerEarth for recruiters?",
        "How do I reset my password?",
        "Can I link my GitHub profile to HackerEarth?",
        "What are the rules for submitting a project?",
        "How are winners determined in contests?",
        "Can I work in a team for hackathons?",
        "How can I contact HackerEarth support?",
        "What are the terms of service for using HackerEarth?",
        "How do I view my past submissions?",
        "Can I edit my submission after the deadline?",
        "How do I register for a corporate challenge?",
        "What kind of prizes are offered in competitions?",
        "How can I improve my ranking on HackerEarth?",
        "Are there coding resources on HackerEarth?",
        "How do I report inappropriate content?",
        "What happens if I violate the rules?",
        "Can I delete my HackerEarth account?",
        "What are HackerEarth's data privacy policies?",
        "How can I verify my email address?",
        "Is HackerEarth available globally?",
        "What types of hackathons does HackerEarth offer?",
        "How do I manage my profile settings?",
        "What is the duration of a typical challenge?",
        "Are challenges beginner-friendly?",
        "Can I take part in multiple challenges at once?",
        "Does HackerEarth have mobile support?",
        "What is HackerEarth's leaderboard system?",
        "How do I use the code editor?",
        "Can I collaborate with others on a project?",
        "What is HackerEarth’s plagiarism policy?",
        "How do I earn points on HackerEarth?",
        "Are there tutorials available for beginners?",
        "What happens if there is a tie in a contest?",
        "How do I view the rules for a challenge?",
        "What are the supported browsers for HackerEarth?",
        "Can I integrate HackerEarth with Slack?",
        "What is HackerEarth's API?",
        "How do I submit feedback to HackerEarth?",
        "What is the refund policy for paid features?",
        "What is the format of questions in challenges?",
        "How do I practice coding on HackerEarth?",
        "Can I download my code submissions?",
        "How do I join a team on HackerEarth?",
        "What are the system requirements for using HackerEarth?",
        "Can I host a coding competition on HackerEarth?",
        "What are the benefits of participating in hackathons?",
        "Does HackerEarth support machine learning challenges?",
        "How do I showcase my skills to recruiters?",
        "What are the prerequisites for taking part in challenges?",
        "Can I view the leaderboard for a specific challenge?",
        "How does HackerEarth calculate rankings?",
        "Is HackerEarth available in multiple languages?",
        "Can I earn certificates for completing challenges?",
        "What is the difference between HackerEarth and HackerRank?",
        "How do I follow companies on HackerEarth?",
        "Can I import projects from GitHub to HackerEarth?",
        "What kind of challenges are available on HackerEarth?",
        "Does HackerEarth support competitive programming?",
        "How do I access the HackerEarth API?",
        "Can I set up coding interviews with HackerEarth?",
        "What is HackerEarth's community portal?",
        "How do I report technical issues with the platform?",
        "Can I participate in challenges on behalf of a company?",
        "What are the coding environments supported?",
        "How do I cancel my subscription?",
        "What is HackerEarth’s mission?",
        "Can I view sample projects for inspiration?",
        "How do I save my progress on coding challenges?",
        "What are the rules for plagiarism on HackerEarth?",
        "Can I host a private event with HackerEarth?",
        "What types of assessments does HackerEarth offer?",
        "How do I get featured on HackerEarth?",
        "Does HackerEarth provide career guidance?",
        "How do I manage my notifications?",
        "What is HackerEarth's support response time?",
        "How do I use HackerEarth for hiring?",
        "Are there any student discounts available?",
        "How do I manage my subscriptions?",
        "Can I participate in data science challenges?",
        "How does HackerEarth support developers?",
        "What are HackerEarth's community guidelines?",
        "Can I view past winning projects?",
        "What are the advantages of HackerEarth for coders?",
        "How do I create a custom assessment?",
        "What is the HackerEarth API documentation?",
        "How do I find mentors on HackerEarth?",
        "Can I link HackerEarth to my LinkedIn profile?",
        "What is the HackerEarth developer survey?"
    ]

    # Paths to embedding files
    embedding_files = [
        'RecursiveSplit_SentenceTransformer.csv',
        'SentenceTransformerEmbedding.csv',
        'word2vec_embedding.csv'
    ]

    # Output CSV file
    output_csv = "questions_and_answers.csv"

    # Process questions and save results


def similarity_score(question, response):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([question, response])
    return cosine_similarity(vectors[0:1], vectors[1:2])[0, 0]

# General function to process data
def process_data_from_matrix(matrix):
    # Convert matrix to DataFrame for easier processing
    column_names = ['question', 'response1', 'response2', 'response3']
    data = pd.DataFrame(matrix, columns=column_names)
    
    results = []
    embedding_scores = [0, 0, 0]
    total_scores = [0, 0, 0]
    average_scores = [0, 0, 0]

    for index, row in data.iterrows():
        question = row['question']
        response1 = row['response1']
        response2 = row['response2']
        response3 = row['response3']
        
        scores = [
            similarity_score(question, response1),
            similarity_score(question, response2),
            similarity_score(question, response3)
        ]
        
        for i in range(3):
            total_scores[i] += scores[i]
            average_scores[i] = total_scores[i] / (index + 1)
        
        best_response_index = scores.index(max(scores))
        best_response = f"Response {best_response_index + 1}"
        embedding_scores[best_response_index] += 1
        
        results.append({
            'score1': scores[0],
            'score2': scores[1],
            'score3': scores[2],
            'best_response': best_response,
            'embedding_score1': embedding_scores[0],
            'embedding_score2': embedding_scores[1],
            'embedding_score3': embedding_scores[2],
            'average_score1': average_scores[0],
            'average_score2': average_scores[1],
            'average_score3': average_scores[2],
            'total_score1': total_scores[0],
            'total_score2': total_scores[1],
            'total_score3': total_scores[2]
        })
    
    return pd.DataFrame(results)

def main():
    
    matrix = process_questions(questions, embedding_files, output_csv, k=3)
        
    
    results_df = process_data_from_matrix(matrix)
    results_df.to_csv("test_results.csv", index=False)  # Save results if needed
    print(results_df)

if __name__ == "__main__":
    main()


