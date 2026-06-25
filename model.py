import re
import time
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_NAME = "yiyanghkust/finbert-tone"
MAX_TOKENS = 450  # safe buffer below 512 limit

tokenizer: BertTokenizer = None
model: BertForSequenceClassification = None
labels: list[str] = []


def load_model():
    global tokenizer, model, labels
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]


def _split_into_chunks(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        token_len = len(tokenizer.tokenize(sent))
        if current_len + token_len > MAX_TOKENS:
            if current:
                chunks.append(" ".join(current))
            current = [sent]
            current_len = token_len
        else:
            current.append(sent)
            current_len += token_len

    if current:
        chunks.append(" ".join(current))

    return chunks or [text]


def analyze(text: str) -> dict:
    start = time.time()
    chunks = _split_into_chunks(text)

    all_probs: list[list[float]] = []
    weights: list[int] = []

    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze().tolist()
        all_probs.append(probs)
        weights.append(inputs["input_ids"].shape[-1])

    total_weight = sum(weights)
    n = len(labels)
    avg = [
        sum(all_probs[i][j] * weights[i] for i in range(len(chunks))) / total_weight
        for j in range(n)
    ]

    top_idx = avg.index(max(avg))

    return {
        "sentiment": labels[top_idx].lower(),
        "confidence": round(avg[top_idx], 4),
        "scores": {labels[j].lower(): round(avg[j], 4) for j in range(n)},
        "chunks_analyzed": len(chunks),
        "processing_time_ms": int((time.time() - start) * 1000),
    }
