from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator


def _model():
    import model

    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    _model().load_model()
    yield


app = FastAPI(
    title="Earnings Sentiment API",
    description="Analyze earnings call transcripts and SEC filings for financial sentiment using FinBERT.",
    version="1.0.0",
    lifespan=lifespan,
)


class AnalyzeRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        text = v.strip()
        if len(text) < 50:
            raise ValueError("Text must be at least 50 characters.")
        if len(text) > 150_000:
            raise ValueError("Text exceeds 150,000 character limit.")
        return text


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    try:
        return _model().analyze(req.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
