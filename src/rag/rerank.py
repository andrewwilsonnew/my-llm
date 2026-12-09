import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# A cross-encoder reranker: it reads the question and a passage together and scores how well the passage answers it,
# which an embedding (each text squeezed into one vector on its own) can't. Too slow to run over a whole collection,
# so the store fetches the nearest candidates by embedding and the reranker orders those. Scores are logits: above
# 0 means relevant for the MS MARCO cross-encoders, which is what makes min_score a usable cut-off.
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

class Reranker:
    def __init__(self, model=MODEL, device="cpu"):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, question, texts, batch=32):
        scores = []
        for i in range(0, len(texts), batch):
            enc = self.tok([question] * len(texts[i:i + batch]), texts[i:i + batch], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            scores += self.model(**enc).logits[:, 0].float().cpu().tolist()
        return scores
