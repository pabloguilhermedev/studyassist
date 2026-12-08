"""Provedores de IA. GeminiProvider usa a API REST do Google AI Studio; MockProvider é local e determinístico
(usado nos testes automatizados e como modo de demonstração quando não há chave)."""
import json, math, re, time, unicodedata
import numpy as np
import httpx
from . import config

NOT_ENOUGH = "INFORMACAO_INSUFICIENTE"
STOP = set("a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sobre entre e ou que qual quais quem como quando onde "
           "se ao aos à às é são foi ser ter tem há mais menos muito muita já não sua seu suas seus este esta estes estas isso isto "
           "the of and to in is are what which who how when where".split())

def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))

def tokens(text: str):
    out = []
    for w in re.findall(r"[a-z0-9]+", norm(text)):
        if w in STOP or len(w) < 3:
            continue
        out.append(w[:6])  # "stemming" simples por truncamento
    return out

class AIError(Exception):
    pass

class MockProvider:
    name = "mock"
    model = "mock-hash-embedding-v1"
    DIM = 1024

    def embed(self, texts, kind="doc"):
        m = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokens(t)
            for w in toks:
                m[i, hash_w(w) % self.DIM] += 1.0
            n = np.linalg.norm(m[i])
            if n:
                m[i] /= n
        return m

    def generate(self, system, user, op="answer", context=None, question=None):
        # Geração extrativa: escolhe as frases dos trechos com maior sobreposição com a pergunta.
        context = context or []
        if op == "answer":
            qt = set(tokens(question or ""))
            sents = []
            for c in context:
                for s in split_sentences(c["text"]):
                    sc = len(qt & set(tokens(s)))
                    if sc:
                        sents.append((sc, s))
            if not sents:
                return NOT_ENOUGH
            sents.sort(key=lambda x: -x[0])
            return " ".join(s for _, s in sents[:2])
        if op == "summary":
            sents = [split_sentences(c["text"])[0] for c in context if split_sentences(c["text"])]
            return "\n".join("- " + s for s in sents[:8])
        if op == "quiz":
            n = int((question or "5"))
            return json.dumps(mock_quiz(context, n), ensure_ascii=False)
        raise AIError("operação desconhecida")

def hash_w(w: str) -> int:
    h = 2166136261
    for ch in w.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h

def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [p for p in parts if len(p) > 25]

def mock_quiz(context, n):
    sents = []
    for c in context:
        sents += split_sentences(c["text"])
    words = {}
    for s in sents:
        for w in re.findall(r"[A-Za-zÀ-ÿ]{6,}", s):
            words.setdefault(w, 0)
    vocab = list(words)
    out = []
    for s in sents:
        cands = [w for w in re.findall(r"[A-Za-zÀ-ÿ]{6,}", s)]
        if not cands:
            continue
        ans = max(cands, key=len)
        distract = [w for w in vocab if w != ans and w.lower() != ans.lower()][:3]
        if len(distract) < 3:
            continue
        opts = distract + [ans]
        opts.sort(key=lambda w: hash_w(w + s))
        out.append({"question": "Complete a frase: " + s.replace(ans, "_____", 1), "options": opts, "answer_index": opts.index(ans)})
        if len(out) >= n:
            break
    return out

class GeminiProvider:
    name = "gemini"

    def __init__(self, client: httpx.Client | None = None):
        self.model = config.GEMINI_TEXT_MODEL
        self.embed_model = config.GEMINI_EMBED_MODEL
        self.base = "https://generativelanguage.googleapis.com/v1beta"
        self.client = client or httpx.Client(timeout=config.AI_TIMEOUT)

    def _post(self, path, body):
        last = None
        for attempt in range(config.AI_RETRIES + 1):
            try:
                r = self.client.post(f"{self.base}/{path}", json=body, headers={"x-goog-api-key": config.GEMINI_API_KEY})
                if r.status_code in (429, 500, 502, 503, 504):
                    last = AIError(f"Gemini HTTP {r.status_code}")
                    time.sleep(min(2 ** attempt, 4) if config.AI_RETRIES else 0)
                    continue
                if r.status_code >= 400:
                    raise AIError(f"Gemini HTTP {r.status_code}")
                return r.json()
            except httpx.HTTPError as e:
                last = AIError(f"falha de rede: {type(e).__name__}")
                time.sleep(min(2 ** attempt, 4))
        raise last or AIError("falha desconhecida")

    def embed(self, texts, kind="doc"):
        task = "RETRIEVAL_DOCUMENT" if kind == "doc" else "RETRIEVAL_QUERY"
        vecs = []
        for i in range(0, len(texts), 50):
            batch = texts[i:i + 50]
            body = {"requests": [{"model": f"models/{self.embed_model}", "content": {"parts": [{"text": t}]}, "taskType": task} for t in batch]}
            data = self._post(f"models/{self.embed_model}:batchEmbedContents", body)
            vecs += [e["values"] for e in data["embeddings"]]
        m = np.array(vecs, dtype=np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1
        return m / n

    def generate(self, system, user, op="answer", context=None, question=None):
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048}}
        if op == "quiz":
            body["generationConfig"]["responseMimeType"] = "application/json"
        data = self._post(f"models/{self.model}:generateContent", body)
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            raise AIError("resposta vazia do modelo")

_provider = None
def get_provider():
    global _provider
    if _provider is None:
        _provider = GeminiProvider() if config.AI_PROVIDER == "gemini" else MockProvider()
    return _provider

def set_provider(p):
    global _provider
    _provider = p
