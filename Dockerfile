Copy

# ── Internship Fit Analyzer — Dockerfile ──────────────
FROM python:3.11-slim
 
WORKDIR /app
 
# Install system deps
RUN apt-get update && apt-get install -y \
    gcc g++ libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*
 
# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# Download NLP models at build time (faster cold start)
RUN python -m spacy download en_core_web_sm
RUN python -c "import nltk; nltk.download('stopwords', quiet=True)"
 
# Pre-download BERT model at build time
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
 
# Copy app files
COPY . .
 
# Expose port
EXPOSE 8000
 
# Run
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
 