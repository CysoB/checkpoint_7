import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def prepare_corpus():

    corpus = [
        "Artificial Intelligence is transforming industries by automating processes and enabling data-driven decisions.",
        "FAISS enables efficient vector similarity search for large-scale machine learning applications.",
        "Machine learning models require high-quality data and proper preprocessing techniques.",
        "Python is widely used for data science tasks, including data analysis and visualization.",
        "Deep learning neural networks can process complex patterns in images and text.",
        "Natural Language Processing helps computers understand and generate human language.",
        "Cloud computing provides scalable infrastructure for deploying AI applications.",
        "Data scientists use statistical methods to extract insights from large datasets.",
        "Computer vision algorithms can identify objects and patterns in digital images.",
        "Reinforcement learning agents learn optimal strategies through trial and error.",
        "Big data technologies handle massive volumes of information efficiently.",
        "Neural networks are inspired by the structure of the human brain.",
        "Transfer learning allows models to leverage knowledge from related tasks.",
        "Feature engineering is crucial for improving machine learning model performance.",
        "Model evaluation metrics help assess the quality of predictions.",
        "Ensemble methods combine multiple models to achieve better accuracy.",
        "Gradient descent is a fundamental optimization algorithm in machine learning.",
        "Overfitting occurs when models memorize training data instead of learning patterns.",
        "Cross-validation helps estimate model performance on unseen data.",
        "Hyperparameter tuning optimizes model configuration for better results."
    ]
    
    return corpus


def generate_embeddings(corpus):
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    embeddings = model.encode(corpus, convert_to_numpy=True, show_progress_bar=True)
    
    print(f"✓ Embeddings generated: shape {embeddings.shape}")
    print(f"  - Number of documents: {embeddings.shape[0]}")
    print(f"  - Embedding dimension: {embeddings.shape[1]}")
    
    return embeddings, model


def build_faiss_index(embeddings):

    d = embeddings.shape[1]
    print(f"  - Embedding dimension: {d}")
    
    index = faiss.IndexFlatL2(d)
    print("✓ Index created: IndexFlatL2 (L2 distance)")
    
    embeddings = np.array(embeddings).astype('float32')
    
    index.add(embeddings)
    print(f"✓ Added {index.ntotal} vectors to index")
    
    return index


def search_index(index, query_vector, corpus, k=5):

    query_vector = np.array(query_vector).astype('float32')
    
    D, I = index.search(query_vector, k)
    
    results = []
    for i, idx in enumerate(I[0]):
        results.append({
            "rank": i + 1,
            "index": idx,
            "distance": float(D[0][i]),
            "document": corpus[idx]
        })
    
    return results


def test_retrieval(index, model, corpus):
   
    test_queries = [
        "How can I use AI in industry?",
        "What is machine learning?",
        "Tell me about neural networks",
        "Data science and Python",
        "Vector search and similarity"
    ]
    
    for query in test_queries:
        print(f"\n📝 Query: \"{query}\"")
        print("-" * 80)
        
        query_vector = model.encode([query], convert_to_numpy=True)
        
        results = search_index(index, query_vector, corpus, k=3)
        
        print("Top Results:")
        for result in results:
            print(f"\n  Rank {result['rank']} (Distance: {result['distance']:.4f}):")
            print(f"  {result['document']}")
        
        print("\n" + "=" * 80)


def main():

    print("=" * 80)
    print("FAISS Exercise: Document Embedding and Similarity Search")
    print("=" * 80)
    
    print("-" * 80)
    corpus = prepare_corpus()
    
    print("-" * 80)
    embeddings, model = generate_embeddings(corpus)
    
    print("-" * 80)
    index = build_faiss_index(embeddings)
    
    print("-" * 80)
    test_retrieval(index, model, corpus)
    
    print("\n" + "=" * 80)
    print("Expected Outcome Example")
    print("=" * 80)
    print("\nQuery: \"AI in industry\"")
    print("-" * 80)
    
    query = "AI in industry"
    query_vector = model.encode([query], convert_to_numpy=True)
    results = search_index(index, query_vector, corpus, k=2)
    
    print("Top Results:")
    for result in results:
        print(f"\n  {result['rank']}. {result['document']}")
        print(f"     (Distance: {result['distance']:.4f})")
    
    print("\n" + "=" * 80)
    print("✅ Exercise completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
