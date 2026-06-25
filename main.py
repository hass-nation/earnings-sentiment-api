from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
import model


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.load_model()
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
        if len(v.strip()) < 50:
            raise ValueError("Text must be at least 50 characters.")
        if len(v) > 150_000:
            raise ValueError("Text exceeds 150,000 character limit.")
        return v


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    try:
        return model.analyze(req.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
