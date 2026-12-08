import logging, os, re, shutil, time, json
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import config, ai, rag, security
from .db import db, init_db

logging.basicConfig(level=logging.INFO, format='{"t":"%(asctime)s","lvl":"%(levelname)s","msg":"%(message)s"}')
log = logging.getLogger("studyassist")   # RNF-06: nunca registra texto de documentos nem prompts

app = FastAPI(title="StudyAssist")
STATIC = Path(__file__).resolve().parent.parent / "static"

@app.on_event("startup")
def _startup():
    init_db()

@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.time()
    resp = await call_next(request)
    log.info(f"{request.method} {request.url.path} {resp.status_code} {int((time.time()-t0)*1000)}ms")
    return resp

def current_user(request: Request) -> int:
    h = request.headers.get("authorization", "")
    uid = security.read_token(h[7:]) if h.lower().startswith("bearer ") else None
    if not uid:
        raise HTTPException(401, "Não autenticado.")
    return uid

class Cred(BaseModel):
    email: str = Field(min_length=5, max_length=200)
    password: str = Field(min_length=8, max_length=200)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

@app.get("/api/health")
def health():
    return {"status": "ok", "provider": ai.get_provider().name}

# RF-01
@app.post("/api/register")
def register(c: Cred):
    email = c.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "E-mail inválido.")
    with db() as d:
        if d.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            raise HTTPException(409, "E-mail já cadastrado.")
        cur = d.execute("INSERT INTO users(email,pw_hash) VALUES(?,?)", (email, security.hash_password(c.password)))
        uid = cur.lastrowid
    return {"token": security.make_token(uid), "email": email}

@app.post("/api/login")
def login(c: Cred):
    email = c.email.strip().lower()
    with db() as d:
        u = d.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not u or not security.verify_password(c.password, u["pw_hash"]):
        raise HTTPException(401, "E-mail ou senha incorretos.")
    return {"token": security.make_token(u["id"]), "email": email}

# RF-02
class SpaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)

@app.post("/api/spaces")
def create_space(s: SpaceIn, uid: int = Depends(current_user)):
    with db() as d:
        cur = d.execute("INSERT INTO spaces(user_id,name) VALUES(?,?)", (uid, s.name.strip()))
        return {"id": cur.lastrowid, "name": s.name.strip()}

@app.get("/api/spaces")
def list_spaces(uid: int = Depends(current_user)):
    with db() as d:
        return [dict(r) for r in d.execute("SELECT id,name FROM spaces WHERE user_id=? ORDER BY id", (uid,))]

def own_space(d, uid, space_id):
    if not d.execute("SELECT 1 FROM spaces WHERE id=? AND user_id=?", (space_id, uid)).fetchone():
        raise HTTPException(404, "Espaço não encontrado.")

def own_doc(d, uid, doc_id):
    r = d.execute("SELECT * FROM documents WHERE id=? AND user_id=?", (doc_id, uid)).fetchone()
    if not r:
        raise HTTPException(404, "Documento não encontrado.")
    return r

# RF-03, RF-04, RF-06
@app.post("/api/spaces/{space_id}/documents")
async def upload(space_id: int, bg: BackgroundTasks, file: UploadFile = File(...), uid: int = Depends(current_user)):
    with db() as d:
        own_space(d, uid, space_id)
    data = await file.read(config.MAX_PDF_BYTES + 1)
    if len(data) > config.MAX_PDF_BYTES:
        raise HTTPException(413, "O arquivo excede o limite de 20 MB.")
    if not data.startswith(b"%PDF-") or not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Envie um arquivo PDF válido.")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(file.filename))[:100]
    with db() as d:
        cur = d.execute("INSERT INTO documents(user_id,space_id,filename,stored_path,status) VALUES(?,?,?,?,'aguardando')", (uid, space_id, file.filename[:150], ""))
        doc_id = cur.lastrowid
        path = config.FILES_DIR / f"{uid}_{doc_id}_{safe}"
        d.execute("UPDATE documents SET stored_path=? WHERE id=?", (str(path), doc_id))
    path.write_bytes(data)
    bg.add_task(rag.process_document, doc_id)
    return {"id": doc_id, "filename": file.filename, "status": "aguardando"}

@app.get("/api/spaces/{space_id}/documents")
def list_docs(space_id: int, uid: int = Depends(current_user)):
    with db() as d:
        own_space(d, uid, space_id)
        return [dict(r) for r in d.execute("SELECT id,filename,status,error,pages FROM documents WHERE space_id=? AND user_id=? ORDER BY id", (space_id, uid))]

@app.get("/api/documents/{doc_id}")
def get_doc(doc_id: int, uid: int = Depends(current_user)):
    with db() as d:
        r = own_doc(d, uid, doc_id)
        return {k: r[k] for k in ("id", "filename", "status", "error", "pages")}

# RF-15: apaga arquivo, trechos/vetores e respostas do histórico que usaram o documento
@app.delete("/api/documents/{doc_id}")
def delete_doc(doc_id: int, uid: int = Depends(current_user)):
    with db() as d:
        r = own_doc(d, uid, doc_id)
        d.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
        for h in d.execute("SELECT id,doc_ids FROM history WHERE user_id=?", (uid,)).fetchall():
            if doc_id in json.loads(h["doc_ids"] or "[]"):
                d.execute("DELETE FROM history WHERE id=?", (h["id"],))
        d.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    try:
        Path(r["stored_path"]).unlink(missing_ok=True)
    except OSError:
        pass
    return {"deleted": True}

def save_history(uid, space_id, kind, question, answer, sources, doc_ids=None):
    # doc_ids guarda todos os documentos que entraram no prompt, para a exclusão (RF-15) apagar respostas derivadas
    ids = doc_ids if doc_ids is not None else sorted({s["document_id"] for s in sources})
    with db() as d:
        d.execute("INSERT INTO history(user_id,space_id,kind,question,answer,sources,doc_ids) VALUES(?,?,?,?,?,?,?)",
                  (uid, space_id, kind, question, answer, json.dumps(sources, ensure_ascii=False), json.dumps(ids)))

def ai_guard(fn):
    try:
        return fn()
    except ai.AIError as e:
        log.error(f"falha de IA: {e}")
        raise HTTPException(503, "O serviço de IA está indisponível no momento. Tente novamente em instantes.")

class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)

# RF-07..RF-11
@app.post("/api/spaces/{space_id}/ask")
def ask(space_id: int, q: AskIn, uid: int = Depends(current_user)):
    with db() as d:
        own_space(d, uid, space_id)
    res = ai_guard(lambda: rag.answer(uid, space_id, q.question.strip()))
    save_history(uid, space_id, "pergunta", q.question.strip(), res["answer"], res["sources"], res["used_doc_ids"])
    return res

# RF-12
@app.post("/api/documents/{doc_id}/summary")
def summary(doc_id: int, uid: int = Depends(current_user)):
    with db() as d:
        r = own_doc(d, uid, doc_id)
    if r["status"] != "disponivel":
        raise HTTPException(409, "O documento ainda não está disponível.")
    res = ai_guard(lambda: rag.summarize(uid, doc_id))
    save_history(uid, r["space_id"], "resumo", f"Resumo de {r['filename']}", res["summary"], res["sources"])
    return res

# RF-13
class QuizIn(BaseModel):
    document_id: int | None = None
    space_id: int | None = None
    n: int = Field(default=5, ge=1, le=10)

@app.post("/api/quiz")
def quiz(q: QuizIn, uid: int = Depends(current_user)):
    with db() as d:
        if q.document_id:
            sp = own_doc(d, uid, q.document_id)["space_id"]
        elif q.space_id:
            own_space(d, uid, q.space_id); sp = q.space_id
        else:
            raise HTTPException(422, "Informe document_id ou space_id.")
    res = ai_guard(lambda: rag.make_quiz(uid, space_id=q.space_id, document_id=q.document_id, n=q.n))
    if res is None:
        raise HTTPException(409, "Não há documentos disponíveis para gerar questões.")
    save_history(uid, sp, "questoes", f"Questões ({q.n})", json.dumps(res["questions"], ensure_ascii=False), res["sources"])
    return res

# RF-14
@app.get("/api/spaces/{space_id}/history")
def history(space_id: int, uid: int = Depends(current_user)):
    with db() as d:
        own_space(d, uid, space_id)
        rows = d.execute("SELECT id,kind,question,answer,sources,created_at FROM history WHERE user_id=? AND space_id=? ORDER BY id DESC", (uid, space_id)).fetchall()
    return [{**dict(r), "sources": json.loads(r["sources"] or "[]")} for r in rows]

app.mount("/static", StaticFiles(directory=STATIC), name="static")

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
