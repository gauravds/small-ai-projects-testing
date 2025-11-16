"""
Simple web app for the search engine

Just a basic Flask app with a search interface. Nothing fancy.
"""

from flask import Flask, render_template, request, jsonify
from search_engine import SearchEngine, create_sample_documents

app = Flask(__name__)

# Load up the search engine on startup
print("Initializing search engine...")
documents = create_sample_documents()
search_engine = SearchEngine(documents)
print(f"✓ Search engine ready with {len(search_engine.chunks)} chunks from {len(documents)} documents")


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/search', methods=['POST'])
def search():
    """Handle search - returns top 5 results."""
    data = request.get_json()
    query = data.get('query', '').strip()
    
    if not query:
        return jsonify({'error': 'Query cannot be empty'}), 400
    
    # Run the search
    results = search_engine.search(query, top_k=5)
    
    # Format for frontend
    formatted_results = []
    for result in results:
        formatted_results.append({
            'chunk': result['chunk'],
            'score': round(result['score'], 4),  # round to 4 decimals
            'doc_index': result['doc_index'],
            'chunk_index': result['chunk_index']
        })
    
    return jsonify({
        'query': query,
        'results': formatted_results,
        'total_chunks': len(search_engine.chunks),
        'total_docs': len(documents)
    })


@app.route('/documents', methods=['GET'])
def get_documents():
    """Get list of all documents - not really used but might be useful."""
    docs_info = []
    for i, doc in enumerate(documents):
        docs_info.append({
            'index': i,
            'preview': doc[:200] + '...' if len(doc) > 200 else doc
        })
    return jsonify({'documents': docs_info})


if __name__ == '__main__':
    # Changed port to 5001 because macOS uses 5000 for AirPlay
    app.run(debug=True, host='0.0.0.0', port=5001)

