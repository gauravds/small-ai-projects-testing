"""
Simple search engine using TF-IDF and cosine similarity

Built this for an assignment - basically the retrieval part of RAG.
Chunks documents and ranks them by similarity to query.
"""

import nltk
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Had to add this - newer nltk version needs punkt_tab
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class SearchEngine:
    """Simple search engine - TF-IDF + cosine similarity."""
    
    def __init__(self, documents):
        """
        Initialize with documents.
        
        Args:
            documents: List of document strings
        """
        self.original_documents = documents
        self.chunks = []
        self.chunk_to_doc = []  # track which doc each chunk came from
        
        # Break docs into chunks
        self._chunk_documents()
        
        # Setup vectorizer - using unigrams and bigrams
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),  # unigrams and bigrams
            max_features=5000  # limit features to keep it fast
        )
        
        # Vectorize all chunks
        self.chunk_vectors = self.vectorizer.fit_transform(self.chunks)
    
    def _chunk_documents(self):
        """Chunk docs into groups of 3 sentences."""
        for doc_idx, doc in enumerate(self.original_documents):
            sentences = sent_tokenize(doc)
            
            # Group every 3 sentences (assignment requirement)
            for i in range(0, len(sentences), 3):
                chunk = ' '.join(sentences[i:i+3])
                if chunk.strip():  # skip empty chunks
                    self.chunks.append(chunk)
                    self.chunk_to_doc.append(doc_idx)
    
    def search(self, query, top_k=5):
        """
        Search for relevant chunks.
        
        Args:
            query: search query
            top_k: how many results to return
            
        Returns:
            list of dicts with chunk, score, doc_index, chunk_index
        """
        # Convert query to vector
        query_vector = self.vectorizer.transform([query])
        
        # Calculate similarity scores
        similarities = cosine_similarity(query_vector, self.chunk_vectors)[0]
        
        # Get top k (reverse sort to get highest first)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build result list
        results = []
        for idx in top_indices:
            chunk_text = self.chunks[idx]
            score = float(similarities[idx])
            doc_index = self.chunk_to_doc[idx]
            results.append({
                'chunk': chunk_text,
                'score': score,
                'doc_index': doc_index,
                'chunk_index': int(idx)
            })
        
        return results
    
    def get_document_info(self, doc_index):
        """Get information about the original document."""
        return {
            'index': doc_index,
            'preview': self.original_documents[doc_index][:200] + '...' 
                if len(self.original_documents[doc_index]) > 200 
                else self.original_documents[doc_index]
        }


def create_sample_documents():
    """Sample docs for testing - just made up some realistic content."""
    documents = [
        # AI Analytics Tool
        """
        Our new AI analytics tool leverages advanced machine learning algorithms to provide 
        real-time insights into business performance. The platform uses natural language 
        processing to analyze customer feedback and sentiment. With deep learning capabilities, 
        it can predict market trends and identify opportunities for growth. The tool integrates 
        seamlessly with existing data warehouses and provides intuitive dashboards for 
        stakeholders. Machine learning models are continuously trained on new data to improve 
        accuracy over time.
        """,
        
        # Finance Report
        """
        The quarterly finance report shows strong revenue growth across all business units. 
        Operating expenses have been reduced by 15% through strategic cost-cutting measures. 
        The balance sheet remains healthy with cash reserves exceeding projections. 
        Investment in research and development has increased by 20% this quarter. 
        Shareholders can expect positive returns based on current performance metrics.
        """,
        
        # Cloud Infrastructure
        """
        Our cloud infrastructure migration to AWS and Azure has been completed successfully. 
        The multi-cloud strategy provides redundancy and reduces vendor lock-in risks. 
        Azure services handle our primary workloads while AWS supports our analytics pipeline. 
        Infrastructure costs have decreased by 30% compared to on-premises solutions. 
        The new setup supports auto-scaling and high availability requirements.
        """,
        
        # Marketing Campaign
        """
        The new marketing campaign focuses on SEO optimization and content marketing strategies. 
        We've improved our search engine rankings through targeted keyword research and 
        backlink building. Social media engagement has increased by 40% since campaign launch. 
        The content strategy emphasizes thought leadership in our industry vertical. 
        Conversion rates from organic search traffic have doubled in the past quarter.
        """,
        
        # AI Tool and Machine Learning
        """
        Our development team has created an innovative AI tool that combines machine learning 
        with traditional analytics. The tool uses supervised learning algorithms to classify 
        customer segments. Machine learning models are deployed using containerized microservices. 
        The AI tool processes millions of data points in real-time. We're exploring deep 
        learning techniques to enhance the tool's predictive capabilities.
        """
    ]
    
    # Clean up whitespace
    return [doc.strip() for doc in documents]


if __name__ == "__main__":
    # Quick test
    print("Initializing search engine with sample documents...")
    documents = create_sample_documents()
    engine = SearchEngine(documents)
    
    print(f"✓ Created {len(engine.chunks)} chunks from {len(documents)} documents\n")
    
    # Test with a sample query
    query = "AI and machine learning"
    print(f"Searching for: '{query}'\n")
    
    results = engine.search(query, top_k=5)
    
    print("Top 5 Results:")
    print("="*80)
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Score: {result['score']:.4f} | Document {result['doc_index']}")
        print(f"   Chunk: {result['chunk'][:150]}...")
        print("-"*80)

