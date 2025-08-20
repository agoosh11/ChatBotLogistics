import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer()

def similarity_score(question, response):
    vectors = vectorizer.fit_transform([question, response])
    return cosine_similarity(vectors[0:1], vectors[1:2])[0, 0]

#csv_file = "testquery.csv" 
csv_file = "questions_and_answers_excel_ready.csv" 

test_data = pd.read_csv(csv_file)

results = []
embedding_scores = [0, 0, 0]

total_scores = [0, 0, 0]
average_scores = [0, 0, 0]

for index, row in test_data.iterrows():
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
        # 'question': question,
        # 'response1': response1,
        # 'response2': response2,
        # 'response3': response3,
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

results_df = pd.DataFrame(results)
results_df.to_csv("test_results.csv", index=False)

print(results)
