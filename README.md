# StudyAssist

Aplicação web em que estudantes enviam PDFs e fazem perguntas sobre o conteúdo (RAG), com fontes, resumos e questões de múltipla escolha.

## Rodar localmente
```
pip install -r requirements.txt
export GEMINI_API_KEY=...        # chave gratuita do Google AI Studio; sem ela roda em modo demonstração (provedor local "mock")
uvicorn app.main:app --port 8000   # abrir http://localhost:8000
```
## Testes
```
pip install -r requirements-dev.txt
python -m pytest -q tests                      # testes automatizados (provedor simulado)
python eval/run_eval.py                        # avaliação 30 + 10 perguntas (usa o provedor configurado)
GEMINI_API_KEY=... python eval/run_eval.py     # avaliação com o Gemini real
```
## Publicar (gratuito)
- **Render:** novo "Web Service" a partir do repositório (usa `Dockerfile` e `render.yaml`); defina `GEMINI_API_KEY`.
- **Hugging Face Spaces (Docker):** crie um Space "Docker", envie estes arquivos e defina o secret `GEMINI_API_KEY` (porta 7860 já configurada).
- Os dados (SQLite e PDFs) ficam em `/data`; em planos gratuitos o disco pode ser apagado ao reiniciar.
