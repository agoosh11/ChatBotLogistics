import pandas as pd
import numpy as np
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import sys
import traceback
from datetime import datetime
from rouge import Rouge

# Import RAG functionality from appmain
from appmain import find_most_relevant_context, client, vectorizer, tfidf_matrix

# Download NLTK resources if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')

def generate_answer(question):
    """Generate an answer for a question using the RAG system from appmain.py"""
    try:
        # Find relevant contexts using the RAG system
        relevant_contexts, relevant_urls = find_most_relevant_context(question)
        context_with_urls = []
        
        # Combine text with its source URL
        for context, url in zip(relevant_contexts, relevant_urls):
            context_with_urls.append(f"{context}\nSource: {url}")
        
        context = "\n\n".join(context_with_urls)
        
        # Generate response using GPT-4o-mini
        system_content = ("You are a website chatbot. Answer the question to the best of your abilities based on the provided context and conversation history.Be sure that the response is relevant to the question asked. ")
        
        messages = [{"role": "system", "content": system_content}]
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
        
        print(f"Generating answer for: {question[:50]}...")
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )
        
        return completion.choices[0].message.content
        
    except Exception as e:
        print(f"Error generating answer: {str(e)}")
        traceback.print_exc()
        return f"Error: {str(e)}"

def calculate_bleu_score(reference, candidate):
    """Calculate BLEU score between reference and candidate text"""
    smoother = SmoothingFunction().method1
    
    # Tokenize the texts
    reference_tokens = nltk.word_tokenize(reference.lower())
    candidate_tokens = nltk.word_tokenize(candidate.lower())
    
    # BLEU expects a list of references
    return sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=smoother)

def calculate_rouge_scores(reference, candidate):
    """Calculate ROUGE scores between reference and candidate text"""
    try:
        rouge = Rouge()
        # Ensure non-empty inputs (ROUGE will error on empty strings)
        if not reference or not candidate:
            return {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}
        scores = rouge.get_scores(candidate, reference)[0]
        return scores
    except Exception as e:
        print(f"Error calculating ROUGE score: {str(e)}")
        return {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}

def calculate_cosine_similarity(text1, text2):
    """Calculate cosine similarity between two texts"""
    vectorizer = TfidfVectorizer().fit([text1, text2])
    vectors = vectorizer.transform([text1, text2])
    return cosine_similarity(vectors)[0, 1]

def evaluate_embeddings(embedding_name):
    """Evaluate embeddings by testing them against benchmark questions"""
    # Load benchmark data
    print(f"Loading benchmark questions from GStandardBenchmark.csv...")
    try:
        benchmark_df = pd.read_csv('csv/GStandardBenchmark.csv')
    except Exception as e:
        print(f"Error loading benchmark data: {str(e)}")
        return
    
    results = {
        'Question': [],
        'Benchmark_Answer': [],
        f'Generated_Answer_{embedding_name}': [],
        f'BLEU_Score_{embedding_name}': [],
        f'Cosine_Similarity_{embedding_name}': [],
        f'ROUGE-1_{embedding_name}': [],
        f'ROUGE-2_{embedding_name}': [],
        f'ROUGE-L_{embedding_name}': []
    }
    
    print(f"Evaluating {embedding_name} against {len(benchmark_df)} benchmark questions...")
    
    for idx, row in benchmark_df.iterrows():
        question = row['Question']
        benchmark_answer = row['Generated Answer']
        
        print(f"Processing question {idx+1}/{len(benchmark_df)}: {question[:50]}...")
        
        try:
            # Generate answer
            generated_answer = generate_answer(question)
            
            # Calculate metrics
            bleu = calculate_bleu_score(benchmark_answer, generated_answer)
            cosine_sim = calculate_cosine_similarity(benchmark_answer, generated_answer)
            rouge_scores = calculate_rouge_scores(benchmark_answer, generated_answer)
            
            # Store results
            results['Question'].append(question)
            results['Benchmark_Answer'].append(benchmark_answer)
            results[f'Generated_Answer_{embedding_name}'].append(generated_answer)
            results[f'BLEU_Score_{embedding_name}'].append(bleu)
            results[f'Cosine_Similarity_{embedding_name}'].append(cosine_sim)
            results[f'ROUGE-1_{embedding_name}'].append(rouge_scores['rouge-1']['f'])
            results[f'ROUGE-2_{embedding_name}'].append(rouge_scores['rouge-2']['f'])
            results[f'ROUGE-L_{embedding_name}'].append(rouge_scores['rouge-l']['f'])
            
            print(f"  BLEU: {bleu:.4f}, Cosine: {cosine_sim:.4f}, ROUGE-1: {rouge_scores['rouge-1']['f']:.4f}, " 
                  f"ROUGE-2: {rouge_scores['rouge-2']['f']:.4f}, ROUGE-L: {rouge_scores['rouge-l']['f']:.4f}")
            
        except Exception as e:
            print(f"Error processing question: {str(e)}")
            traceback.print_exc()
            
            # Ask user whether to continue
            choice = input("Continue with next question? (y/n): ").lower()
            if choice != 'y':
                print("Evaluation stopped by user.")
                break
    
    # Calculate mean scores
    if results[f'BLEU_Score_{embedding_name}']:
        mean_bleu = np.mean(results[f'BLEU_Score_{embedding_name}'])
        mean_cosine = np.mean(results[f'Cosine_Similarity_{embedding_name}'])
        mean_rouge1 = np.mean(results[f'ROUGE-1_{embedding_name}'])
        mean_rouge2 = np.mean(results[f'ROUGE-2_{embedding_name}'])
        mean_rougeL = np.mean(results[f'ROUGE-L_{embedding_name}'])
        
        print(f"\nEvaluation complete for {embedding_name}:")
        print(f"Mean BLEU Score: {mean_bleu:.4f}")
        print(f"Mean Cosine Similarity: {mean_cosine:.4f}")
        print(f"Mean ROUGE-1 Score: {mean_rouge1:.4f}")
        print(f"Mean ROUGE-2 Score: {mean_rouge2:.4f}")
        print(f"Mean ROUGE-L Score: {mean_rougeL:.4f}")
        
        # Combined scores
        print(f"\nCombined Scores:")
        print(f"BLEU + Cosine (out of 2): {mean_bleu + mean_cosine:.4f}")
        print(f"ROUGE-1 + ROUGE-2 (out of 2): {mean_rouge1 + mean_rouge2:.4f}")
        print(f"ROUGE-L + Cosine (out of 2): {mean_rougeL + mean_cosine:.4f}")
        
        # Add means to the results
        results[f'Mean_BLEU_{embedding_name}'] = [mean_bleu] + [''] * (len(results['Question'])-1)
        results[f'Mean_Cosine_{embedding_name}'] = [mean_cosine] + [''] * (len(results['Question'])-1)
        results[f'Mean_ROUGE-1_{embedding_name}'] = [mean_rouge1] + [''] * (len(results['Question'])-1)
        results[f'Mean_ROUGE-2_{embedding_name}'] = [mean_rouge2] + [''] * (len(results['Question'])-1)
        results[f'Mean_ROUGE-L_{embedding_name}'] = [mean_rougeL] + [''] * (len(results['Question'])-1)
        
        # Combined scores
        results[f'Combined_BLEU_Cosine_{embedding_name}'] = [mean_bleu + mean_cosine] + [''] * (len(results['Question'])-1)
        results[f'Combined_ROUGE_{embedding_name}'] = [mean_rouge1 + mean_rouge2] + [''] * (len(results['Question'])-1)
        results[f'Combined_ROUGE-L_Cosine_{embedding_name}'] = [mean_rougeL + mean_cosine] + [''] * (len(results['Question'])-1)
    
    # Save/append results
    save_results(results, embedding_name)

def save_results(results, embedding_name):
    """Save or append results to CSV"""
    results_df = pd.DataFrame(results)
    output_file = 'evaluation_results.csv'
    
    if os.path.exists(output_file):
        # Read existing file
        print(f"Appending results to existing {output_file}...")
        try:
            existing_df = pd.read_csv(output_file)
            
            # If the file already has data for this embedding, ask user what to do
            embedding_columns = [col for col in existing_df.columns if embedding_name in col]
            if embedding_columns:
                choice = input(f"Results for {embedding_name} already exist. Overwrite? (y/n): ").lower()
                if choice == 'y':
                    # Remove existing columns for this embedding
                    existing_df = existing_df.drop(columns=embedding_columns)
                else:
                    # Add timestamp to embedding name to make it unique
                    timestamp = datetime.now().strftime("%m%d_%H%M")
                    new_embedding_name = f"{embedding_name}_{timestamp}"
                    print(f"Using new embedding name: {new_embedding_name}")
                    
                    # Rename columns in results_df
                    for col in list(results_df.columns):
                        if embedding_name in col:
                            new_col = col.replace(embedding_name, new_embedding_name)
                            results_df = results_df.rename(columns={col: new_col})
            
            # Merge dataframes
            columns_to_keep = [col for col in results_df.columns 
                               if col not in ['Question', 'Benchmark_Answer'] 
                               or col not in existing_df.columns]
            
            merged_df = pd.merge(existing_df, results_df[columns_to_keep], 
                                 left_on='Question', right_on='Question', 
                                 how='outer')
            
            merged_df.to_csv(output_file, index=False)
            print(f"Results appended to {output_file}")
            
        except Exception as e:
            print(f"Error appending to existing file: {str(e)}")
            traceback.print_exc()
            
            # Create backup of results
            backup_file = f'evaluation_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
            results_df.to_csv(backup_file, index=False)
            print(f"Results saved to backup file: {backup_file}")
    else:
        # Create new file
        print(f"Creating new results file: {output_file}...")
        results_df.to_csv(output_file, index=False)
        print(f"Results saved to {output_file}")

if __name__ == "__main__":
    # Get embedding name from command line or prompt
    if len(sys.argv) > 1:
        embedding_name = sys.argv[1]
    else:
        embedding_name = input("Enter the name of the embedding technique (e.g., SentenceTransformerEmbedding): ")
    
    evaluate_embeddings(embedding_name)