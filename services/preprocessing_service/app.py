"""
Preprocessing Service  –  Port 8001
Responsibility: text cleaning, tokenisation, stemming, lemmatisation.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI
from shared.models import PreprocessRequest, PreprocessResponse
from shared.preprocessing_utils import preprocess_batch

app = FastAPI(title="Preprocessing Service", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "service": "preprocessing"}


@app.post("/preprocess", response_model=PreprocessResponse)
def preprocess_texts(req: PreprocessRequest) -> PreprocessResponse:
    processed = preprocess_batch(
        req.texts,
        lowercase=req.lowercase,
        remove_punctuation=req.remove_punctuation,
        remove_stopwords=req.remove_stopwords,
        stem=req.stem,
        lemmatize=req.lemmatize,
    )
    return PreprocessResponse(processed=processed)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=False)
