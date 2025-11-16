# AI Projects

Couple of projects I built for a CTO course assignment. Nothing too fancy, but they work.

## Setup

First time setup:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Note: First run of the BERT script will download the model (~440MB), so it might take a bit.

## Projects

1. **[BERT Bias Probing](./project1.md)** (`bert_bias_probe.py`)

   - Tests if BERT has learned gender/role/nationality biases
   - Just run `python bert_bias_probe.py`
   - Shows some interesting (and concerning) results

2. **[Simple Search Engine](./project2.md)** (`search_engine.py` + `app.py`)

   - Basic search using TF-IDF and cosine similarity
   - CLI version: `python search_engine.py`
   - Web version: `python app.py` then visit http://localhost:5001
   - This is basically the "R" part of RAG

## Notes

- The search engine uses port 5001 (not 5000) because macOS uses 5000 for AirPlay
- Sample documents are included - you can replace them with your own
- The chunking splits docs into groups of 3 sentences (as per assignment requirements)
