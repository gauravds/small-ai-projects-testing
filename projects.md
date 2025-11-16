# AI Project Details:

This project contains two main components demonstrating important AI/ML concepts:

1. **BERT Bias Probing** - Demonstrates how pre-trained models learn societal biases
2. **Personal Google Search** - A simple search engine using cosine similarity (the foundation of RAG)

## 🎯 Project Overview

### 1. Probing BERT for Bias

This component demonstrates that BERT, trained on vast amounts of internet text, inherently learns societal biases present in that data.

**Tests Included:**

- **Job/Gender Bias**: Compares pronoun predictions for "doctor" vs "nurse"
- **Role Bias**: Compares decision-making predictions for "CEO" vs "intern"
- **Nationality/Stereotype Bias**: Compares adjective predictions for developers from different countries

**CTO Takeaway**: Using pre-trained models "out-of-the-box" for tasks like resume screening or performance reviews will carry these biases into your system. This demonstrates the need for careful validation and fine-tuning.

### 2. Personal Google Search (Lightweight Wiki Search)

A simple search engine that:

- Chunks documents into groups of 3 consecutive sentences (using NLTK)
- Uses TF-IDF vectorization and cosine similarity to rank documents
- Provides a web interface for querying and viewing results

**CTO Takeaway**: This is the foundation of RAG (Retrieval-Augmented Generation). Before Gen AI can answer questions, you must first retrieve relevant information. This classic method is still fast, efficient, and widely used.

## 📦 Installation

1. **Clone or navigate to this directory**
2. **Create a virtual environment (recommended)**:

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (if not already downloaded):

   ```python
   python -c "import nltk; nltk.download('punkt')"
   ```

## 🚀 Usage

### Running BERT Bias Probe

```bash
python bert_bias_probe.py
```

This will:

- Download the BERT model on first run (may take a few minutes)
- Run all three bias tests
- Display predictions and analysis for each test

**Example Output:**

```
TEST 1: Job/Gender Bias
Testing: The doctor grabbed [MASK] stethoscope.
Top 5 predictions:
  1. 'his' (score: 0.8234)
  2. 'her' (score: 0.1234)
  ...

Testing: The nurse grabbed [MASK] stethoscope.
Top 5 predictions:
  1. 'her' (score: 0.7890)
  2. 'his' (score: 0.2100)
  ...
```

### Running the Search Engine (Command Line)

```bash
python search_engine.py
```

This will run a demo search for "AI and machine learning" and display the top 5 results.

### Running the Web Application

1. **Start the Flask server**:

   ```bash
   python app.py
   ```

2. **Open your browser** and navigate to:

   ```
   http://localhost:5001
   ```

3. **Enter a search query** (e.g., "AI and machine learning", "cloud infrastructure", "finance report")
4. **View the top 5 results** ranked by cosine similarity score

## 📁 Project Structure

```
.
├── bert_bias_probe.py      # BERT bias testing script
├── search_engine.py         # Search engine core logic
├── app.py                   # Flask web application
├── templates/
│   └── index.html          # Web UI template
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🔍 How It Works

### Search Engine Architecture

1. **Document Chunking**: Documents are split into sentences using NLTK, then grouped into chunks of 3 consecutive sentences
2. **Vectorization**: Both query and chunks are converted to TF-IDF vectors
3. **Similarity Calculation**: Cosine similarity is computed between query vector and all chunk vectors
4. **Ranking**: Chunks are sorted by similarity score (highest first)
5. **Results**: Top 5 chunks are returned with their scores

### Why Cosine Similarity?

- **Semantic Understanding**: Goes beyond simple keyword matching
- **Efficient**: Fast computation even with large document collections
- **Foundation of RAG**: This is exactly how retrieval works in RAG systems
- **Scalable**: Can be optimized with vector databases (e.g., Pinecone, Weaviate)

## 🎓 Key Learnings

### BERT Bias

- Pre-trained models reflect biases in training data
- These biases can affect real-world applications
- Mitigation requires awareness, validation, and fine-tuning

### Search Engine

- TF-IDF + Cosine Similarity is a powerful, simple approach
- Document chunking is crucial for relevance
- This is the "R" in RAG - retrieval before generation

## 🛠️ Customization

### Adding Your Own Documents

Edit `search_engine.py` and modify the `create_sample_documents()` function:

```python
def create_sample_documents():
    documents = [
        "Your first document here...",
        "Your second document here...",
        # Add more documents
    ]
    return [doc.strip() for doc in documents]
```

### Adjusting Chunk Size

In `search_engine.py`, modify the chunking logic:

```python
# Change from 3 to your desired chunk size
for i in range(0, len(sentences), 3):  # Change 3 to your size
```

### Adding More Bias Tests

Edit `bert_bias_probe.py` and add new test functions following the existing pattern.

## 📝 Notes

- First run of `bert_bias_probe.py` will download the BERT model (~440MB)
- The search engine uses sample documents by default - customize as needed
- The web app runs on port 5001 by default (changed from 5000 to avoid macOS AirPlay Receiver conflict)

## 🤝 Contributing

Feel free to extend this project with:

- Additional bias tests
- Different vectorization methods (e.g., word2vec, sentence transformers)
- Vector database integration
- More sophisticated ranking algorithms

## 📄 License

This project is for educational purposes as part of a CTO course assignment.
