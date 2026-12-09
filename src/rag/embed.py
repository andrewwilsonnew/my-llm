import torch
from transformers import AutoModel, AutoTokenizer

# Sentence embeddings for search, computed here rather than by Chroma: Chroma's own embedder needs onnxruntime, which
# has no build for Python 3.15. The default, BAAI/bge-small-en-v1.5 (33M parameters, 384 dimensions), is trained for
# retrieval: a query gets an instruction in front of it, a passage doesn't, and a text's vector is the normalised
# first ([CLS]) position of the last layer.
MODEL = "BAAI/bge-small-en-v1.5"
QUERY = "Represent this sentence for searching relevant passages: "

class Embedder:
    def __init__(self, model=MODEL, device="cpu", query_prefix=QUERY):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(device).eval()
        self.device, self.query_prefix = device, query_prefix

    @torch.no_grad()
    def __call__(self, texts, query=False, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            part = [self.query_prefix + t if query else t for t in texts[i:i + batch]]
            enc = self.tok(part, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            out += torch.nn.functional.normalize(self.model(**enc).last_hidden_state[:, 0], dim=-1).cpu().tolist()
        return out
