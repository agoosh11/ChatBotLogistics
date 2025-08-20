import pandas as pd
import numpy as np
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os
from datetime import datetime

# Import RAG functionality from appmain
from appmain import client, vectorizer, tfidf_matrix, generate_similar_queries

# Download NLTK resources if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')

def calculate_bleu_score(reference, candidate):
    """Calculate BLEU score between reference and candidate text"""
    smoother = SmoothingFunction().method1
    
    # Tokenize the texts
    reference_tokens = nltk.word_tokenize(reference.lower())
    candidate_tokens = nltk.word_tokenize(candidate.lower())
    
    # BLEU expects a list of references
    return sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=smoother)

def calculate_cosine_similarity(text1, text2):
    """Calculate cosine similarity between two texts"""
    local_vectorizer = TfidfVectorizer().fit([text1, text2])
    vectors = local_vectorizer.transform([text1, text2])
    return cosine_similarity(vectors)[0, 1]

def mmr_selection_with_params(top_indices, doc_embeddings, question_embedding, k, diversity):
    """MMR selection with configurable diversity parameter"""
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

def find_most_relevant_context_with_params(question, k=5, diversity=0.7):
    """Find most relevant context with configurable parameters"""
    from appmain import texts, titles, urls, tfidf_matrix, vectorizer
    
    # Generate alternative queries
    alt_queries = generate_similar_queries(question)
    all_queries = [question] + alt_queries  # Include the original query

    # Convert all queries into embeddings and retrieve matches
    question_vector = vectorizer.transform(all_queries)
    similarities = cosine_similarity(question_vector, tfidf_matrix).mean(axis=0)

    # Get the top k*2 most relevant results (fetching extra for MMR)
    # Ensure we don't request more indices than available
    max_indices = min(k * 2, len(similarities) - 1)
    top_k_indices = similarities.argsort()[-max_indices:][::-1]

    # Apply MMR selection with custom diversity
    selected_indices = mmr_selection_with_params(top_k_indices, tfidf_matrix.toarray(), 
                                               question_vector.toarray()[0], k, diversity)

    # Retrieve contexts
    selected_texts = [f"{titles[i]}: {texts[i]}" for i in selected_indices]
    combined_text = "\n\n".join(selected_texts)
    
    return combined_text

def evaluate_retrieval_parameters():
    """Evaluate different retrieval parameters"""
    # Load the benchmark data
    benchmark_df = pd.read_csv('csv/GStandardBenchmark.csv')
    
    # Define parameter combinations to test
    params = [
        # k=12 with various diversity values
        {"k": 12, "diversity": 0.3, "name": "k12_div0.3"},
        {"k": 12, "diversity": 0.5, "name": "k12_div0.5"},
        {"k": 12, "diversity": 0.7, "name": "k12_div0.7"},
        {"k": 12, "diversity": 0.9, "name": "k12_div0.9"},
        
        # k=15 with various diversity values
        {"k": 15, "diversity": 0.3, "name": "k15_div0.3"},
        {"k": 15, "diversity": 0.5, "name": "k15_div0.5"},
        {"k": 15, "diversity": 0.7, "name": "k15_div0.7"},
        {"k": 15, "diversity": 0.9, "name": "k15_div0.9"},
        
        # k=15 with various diversity values
        {"k": 18, "diversity": 0.3, "name": "k18_div0.3"},
        {"k": 18, "diversity": 0.5, "name": "k18_div0.5"},
        {"k": 18, "diversity": 0.7, "name": "k18_div0.7"},
        {"k": 18, "diversity": 0.9, "name": "k18_div0.9"},

        # k=20 with various diversity values
        {"k": 21, "diversity": 0.3, "name": "k21_div0.3"},
        {"k": 21, "diversity": 0.5, "name": "k21_div0.5"},
        {"k": 21, "diversity": 0.7, "name": "k21_div0.7"},
        {"k": 21, "diversity": 0.9, "name": "k21_div0.9"},
    ]
    
    print(f"WARNING: Testing {len(params)} parameter combinations on {len(benchmark_df)} questions.")
    print(f"This may take a significant amount of time.")
    choice = input("Continue? (y/n): ").lower()
    if choice != 'y':
        print("Evaluation cancelled.")
        return
    
    # Prepare results structure
    results = {
        'Question': [],
        'Benchmark_Answer': []
    }
    
    # Initialize score tracking for each parameter set
    for param in params:
        results[f'BLEU_{param["name"]}'] = []
        results[f'Cosine_{param["name"]}'] = []
    
    # Process each question
    print(f"Evaluating {len(benchmark_df)} questions with different retrieval parameters...")
    
    for idx, row in benchmark_df.iterrows():
        question = row['Question']
        benchmark_answer = row['Generated Answer']
        
        print(f"Processing question {idx+1}/{len(benchmark_df)}: {question[:50]}...")
        
        # Store question and benchmark answer
        results['Question'].append(question)
        results['Benchmark_Answer'].append(benchmark_answer)
        
        # Test each parameter combination
        for param in params:
            print(f"  Testing {param['name']}...")
            
            try:
                # Get retrieved context with specific parameters
                retrieved_context = find_most_relevant_context_with_params(
                    question, 
                    k=param['k'], 
                    diversity=param['diversity']
                )
                
                # Calculate metrics
                bleu = calculate_bleu_score(benchmark_answer, retrieved_context)
                cosine = calculate_cosine_similarity(benchmark_answer, retrieved_context)
                
                # Store results
                results[f'BLEU_{param["name"]}'].append(bleu)
                results[f'Cosine_{param["name"]}'].append(cosine)
                
                print(f"    BLEU: {bleu:.4f}, Cosine: {cosine:.4f}")
                
            except Exception as e:
                print(f"    Error: {str(e)}")
                results[f'BLEU_{param["name"]}'].append(np.nan)
                results[f'Cosine_{param["name"]}'].append(np.nan)
                
                # Ask to continue
                choice = input("Continue with next parameter? (y/n): ").lower()
                if choice != 'y':
                    break
        
        # After each question, calculate and show average scores so far
        print("\nCurrent average scores:")
        for param in params:
            bleu_scores = [x for x in results[f'BLEU_{param["name"]}'] if not pd.isna(x)]
            cos_scores = [x for x in results[f'Cosine_{param["name"]}'] if not pd.isna(x)]
            
            if bleu_scores and cos_scores:
                avg_bleu = np.mean(bleu_scores)
                avg_cos = np.mean(cos_scores)
                print(f"  {param['name']}: BLEU = {avg_bleu:.4f}, Cosine = {avg_cos:.4f}")
    
    # Calculate final averages for each parameter set
    for param in params:
        bleu_col = f'BLEU_{param["name"]}'
        cos_col = f'Cosine_{param["name"]}'
        
        avg_bleu = np.nanmean(results[bleu_col])
        avg_cos = np.nanmean(results[cos_col])
        
        # Add mean rows
        mean_idx = len(results['Question'])
        if mean_idx > 0:
            results['Question'].append(f"AVERAGE_{param['name']}")
            results['Benchmark_Answer'].append("")
            
            for p in params:
                if p == param:
                    results[f'BLEU_{p["name"]}'].append(avg_bleu)
                    results[f'Cosine_{p["name"]}'].append(avg_cos)
                else:
                    results[f'BLEU_{p["name"]}'].append(np.nan)
                    results[f'Cosine_{p["name"]}'].append(np.nan)
    
    # Save results to CSV
    output_file = f'retrieval_parameter_results_{datetime.now().strftime("%Y%m%d_%H%M")}.csv'
    pd.DataFrame(results).to_csv(output_file, index=False)
    
    print(f"\nResults saved to {output_file}")
    print("\nFinal average scores:")
    for param in params:
        bleu_scores = [x for x in results[f'BLEU_{param["name"]}'] if not pd.isna(x) and isinstance(x, (int, float))]
        cos_scores = [x for x in results[f'Cosine_{param["name"]}'] if not pd.isna(x) and isinstance(x, (int, float))]
        
        if bleu_scores and cos_scores:
            avg_bleu = np.mean(bleu_scores[:-1])  # Exclude the average row we added
            avg_cos = np.mean(cos_scores[:-1])  # Exclude the average row we added
            print(f"  {param['name']}: BLEU = {avg_bleu:.4f}, Cosine = {avg_cos:.4f}, Combined = {avg_bleu + avg_cos:.4f}")

if __name__ == "__main__":
    evaluate_retrieval_parameters()