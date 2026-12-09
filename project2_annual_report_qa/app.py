from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from project2_annual_report_qa.chunker import DocumentChunk, build_table_preserving_chunks
from project2_annual_report_qa.extractor import ExtractedDocument, extract_pdf_with_pymupdf
from project2_annual_report_qa.llm_provider import (
    DEFAULT_MODELS,
    get_llm_provider,
    resolve_provider_status,
)
from project2_annual_report_qa.qa_engine import (
    AnnualReportQAEngine,
    BM25ChunkRetriever,
    QAResponse,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="Provider-Agnostic Annual Report Knowledge Engine")


@dataclass
class LoadedReportState:
    document: ExtractedDocument | None = None
    chunks: list[DocumentChunk] | None = None
    retriever: BM25ChunkRetriever | None = None


state = LoadedReportState()


def _index_pdf_locally(pdf_path: Path, original_filename: str) -> LoadedReportState:
    extracted = extract_pdf_with_pymupdf(pdf_path)
    extracted.filename = original_filename
    chunks = build_table_preserving_chunks(extracted)
    retriever = BM25ChunkRetriever(chunks)
    return LoadedReportState(document=extracted, chunks=chunks, retriever=retriever)


def _active_provider_label(provider_override: str | None = None) -> tuple[str, str, bool]:
    status = resolve_provider_status(provider_override)
    return str(status["provider"]), str(status["model"]), bool(status["free_fallback"])


def _template_context(
    *,
    provider: str,
    model: str,
    free_fallback: bool,
    selected_provider: str = "",
    qa_response: QAResponse | None = None,
    error_message: str | None = None,
    status_message: str | None = None,
) -> dict[str, object]:
    env_provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if env_provider not in DEFAULT_MODELS:
        env_provider = "gemini"
    return {
        "provider": provider,
        "model": model,
        "free_fallback": free_fallback,
        "env_provider": env_provider,
        "selected_provider": selected_provider,
        "document": state.document,
        "chunk_count": len(state.chunks) if state.chunks else 0,
        "qa_response": qa_response,
        "error_message": error_message,
        "status_message": status_message,
    }


@app.get("/health")
async def health() -> dict[str, object]:
    provider, model, free_fallback = _active_provider_label()
    return {
        "status": "ok",
        "provider": provider,
        "model": model,
        "free_fallback": free_fallback,
    }


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    provider, model, free_fallback = _active_provider_label()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=_template_context(
            provider=provider,
            model=model,
            free_fallback=free_fallback,
        ),
    )


@app.post("/upload", response_class=HTMLResponse)
async def upload_report(
    request: Request,
    file: UploadFile = File(...),
) -> HTMLResponse:
    provider, model, free_fallback = _active_provider_label()
    error_message = None
    status_message = None

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        error_message = "Please upload a valid .pdf Annual Report file."
    else:
        tmp_path: Path | None = None
        try:
            content = await file.read()
            if not content:
                raise ValueError("Uploaded PDF file is empty.")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)

            indexed = await asyncio.to_thread(_index_pdf_locally, tmp_path, file.filename)

            state.document = indexed.document
            state.chunks = indexed.chunks
            state.retriever = indexed.retriever
            assert indexed.document is not None and indexed.chunks is not None
            status_message = (
                f"Indexed '{indexed.document.filename}' locally with PyMuPDF: "
                f"{indexed.document.page_count} pages, {indexed.document.table_count} tables, "
                f"{len(indexed.chunks)} chunks."
            )
        except Exception as exc:
            error_message = f"Failed to extract PDF locally with PyMuPDF: {exc}"
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=_template_context(
            provider=provider,
            model=model,
            free_fallback=free_fallback,
            error_message=error_message,
            status_message=status_message,
        ),
    )


@app.post("/ask", response_class=HTMLResponse)
async def ask_question(
    request: Request,
    question: str = Form(...),
    provider: str = Form(default=""),
) -> HTMLResponse:
    selected_provider = provider.strip().lower()
    active_provider, model, free_fallback = _active_provider_label(selected_provider or None)
    error_message = None
    qa_response: QAResponse | None = None

    clean_question = question.strip()
    if not state.chunks or not state.document:
        error_message = "Upload an Annual Report PDF first before submitting a query."
    elif not clean_question:
        error_message = "Please enter a question about the Annual Report."
    else:
        try:
            llm = get_llm_provider(provider_override=selected_provider or None)
            engine = AnnualReportQAEngine(
                chunks=state.chunks,
                provider=llm,
                retriever=state.retriever,
            )
            qa_response = await asyncio.to_thread(engine.answer_question, clean_question)
            active_provider = qa_response.provider or active_provider
            model = qa_response.model or model
        except Exception as exc:
            error_message = f"Query failed: {exc}"

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context=_template_context(
            provider=active_provider,
            model=model,
            free_fallback=free_fallback,
            selected_provider=selected_provider,
            qa_response=qa_response,
            error_message=error_message,
        ),
    )
