# Fashion-MNIST Evaluation App

## Project Structure
```
backend/main.py      # FastAPI backend
frontend/app.py      # Streamlit frontend
data/                # Sample images, ground_truth.json, predictions.json
requirements.txt     # Python dependencies
Dockerfile           # Container setup
```

## Local Run Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run FastAPI backend
```bash
uvicorn backend.main:app --reload --port 8000
```

### 3. Run Streamlit frontend
```bash
streamlit run frontend/app.py
```

- FastAPI runs on [http://localhost:8000](http://localhost:8000)
- Streamlit runs on [http://localhost:8501](http://localhost:8501)
