# Earnings Sentiment API

FastAPI service for analyzing earnings-call transcripts and SEC filing text with the `yiyanghkust/finbert-tone` model.

## Endpoints

### `GET /health`

Returns a lightweight health payload:

```json
{"status": "ok"}
```

### `POST /analyze`

Request:

```json
{
  "text": "Long earnings transcript or filing excerpt..."
}
```

The API accepts text between 50 and 150,000 characters after trimming outer whitespace.

Response:

```json
{
  "sentiment": "positive",
  "confidence": 0.8123,
  "scores": {
    "negative": 0.0123,
    "neutral": 0.1754,
    "positive": 0.8123
  },
  "chunks_analyzed": 4,
  "processing_time_ms": 521
}
```

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the generated API docs.

## Test

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Deployment

The repository includes Railway configuration. The deployed service starts with:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```
