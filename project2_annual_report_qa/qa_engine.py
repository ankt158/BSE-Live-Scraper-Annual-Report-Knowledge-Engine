from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from project2_annual_report_qa.chunker import DocumentChunk
from project2_annual_report_qa.llm_provider import LLMProvider

NOT_FOUND_MESSAGE = "Information not found in the provided document"

_STOPWORDS = {
    "the", "is", "are", "was", "were", "what", "which", "who", "whom", "where",
    "when", "how", "why", "in", "on", "at", "of", "for", "to", "from", "by",
    "with", "about", "and", "or", "an", "a", "as", "be", "this", "that", "it",
    "its", "their", "company", "report", "annual", "did", "does", "do", "fy",
}

_PRIMARY_STATEMENT_HEADINGS = (
    "balance sheet",
    "statement of profit and loss",
    "profit and loss",
    "statement of cash flows",
    "cash flow statement",
)

_FINANCIAL_HINTS = {
    "revenue", "profit", "loss", "ebitda", "margin", "asset", "assets",
    "liability", "liabilities", "equity", "cash", "debt", "dividend", "eps",
    "tax", "expense", "expenses", "balance", "income", "borrowings", "pat",
    "pbt", "capex", "depreciation", "segment", "fy", "crore", "million",
}

SYSTEM_PROMPT = f"""You are an audit-grade financial document analyst.
Answer the user's question using ONLY the provided extracted excerpts from the Annual Report.

STRICT RULES:
1. Never use outside knowledge or assumptions.
2. If the exact answer is absent, incomplete, or ambiguous in the provided excerpts, set "found": false, set "answer": "{NOT_FOUND_MESSAGE}", and return an empty "citations" list.
3. Every supported answer MUST include one or more citations with:
   - "page_number": integer page number exactly as labeled in the excerpt header.
   - "section": section name from the excerpt header.
   - "excerpt": an EXACT verbatim textual or Markdown table excerpt copied from the provided context that proves the answer.
4. Preserve exact figures, signs, units (e.g., ₹ in Crores, $ in Millions), and fiscal years.

Return valid JSON only matching this exact schema:
{{
  "found": true,
  "answer": "Concise, audit-grade answer grounded in the excerpts.",
  "citations": [
    {{
      "page_number": 42,
      "section": "Consolidated Balance Sheet",
      "excerpt": "Exact verbatim text or table lines from the provided context"
    }}
  ]
}}
"""


@dataclass(frozen=True)
class Citation:
    page_number: int
    section: str
    excerpt: str
    verified: bool = True


@dataclass(frozen=True)
class QAResponse:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    provider: str = ""
    model: str = ""


def _tokenize(text: str) -> list[str]:
    normalized_nums = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", normalized_nums)
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _numeric_tokens(text: str) -> set[str]:
    normalized_nums = re.sub(r"(?<=\d),(?=\d)", "", text)
    return set(re.findall(r"\d+(?:\.\d+)?", normalized_nums))


class BM25ChunkRetriever:
    """Fast, local BM25 retriever tailored for financial statements and notes."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._doc_tokens: list[list[str]] = [
            _tokenize(f"{c.section} {c.content}") for c in chunks
        ]
        self._section_tokens: list[set[str]] = [
            set(_tokenize(c.section)) for c in chunks
        ]
        self._doc_freqs: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for token in set(tokens):
                self._doc_freqs[token] += 1

        self._num_docs = len(chunks)
        self._avg_len = (
            sum(len(t) for t in self._doc_tokens) / self._num_docs
            if self._num_docs
            else 1.0
        )

    def retrieve(self, query: str, top_k: int = 10) -> list[DocumentChunk]:
        query_tokens = _tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        wants_financial_table = any(tok in _FINANCIAL_HINTS for tok in query_tokens)
        query_token_set = set(query_tokens)
        wants_consolidated = "consolidated" in query_token_set
        wants_standalone = "standalone" in query_token_set
        k1 = 1.5
        b = 0.35
        scored: list[tuple[float, DocumentChunk]] = []

        for chunk, tokens, sec_tokens in zip(
            self.chunks, self._doc_tokens, self._section_tokens
        ):
            if not tokens:
                continue
            tf = Counter(tokens)
            doc_len = len(tokens)
            score = 0.0

            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (doc_len / self._avg_len))
                score += idf * ((freq * (k1 + 1.0)) / denom)

            if score > 0:
                sec_lower = chunk.section.lower()
                is_note_section = sec_lower.startswith(("to the ", "notes"))
                is_primary_stmt = (
                    not is_note_section
                    and any(h in sec_lower for h in _PRIMARY_STATEMENT_HEADINGS)
                )
                if wants_financial_table and chunk.chunk_type == "table":
                    score *= 1.45 if is_primary_stmt else 1.15
                if sec_tokens and (query_token_set & sec_tokens):
                    score *= 1.15
                if wants_consolidated and "consolidated" in sec_lower and not is_note_section:
                    score *= 1.25
                elif wants_standalone and "standalone" in sec_lower and not is_note_section:
                    score *= 1.25
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


def _extract_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned, strict=False)
        return parsed if isinstance(parsed, dict) else {"found": False, "answer": NOT_FOUND_MESSAGE, "citations": []}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return {"found": False, "answer": NOT_FOUND_MESSAGE, "citations": []}
        try:
            parsed = json.loads(match.group(0), strict=False)
            return parsed if isinstance(parsed, dict) else {"found": False, "answer": NOT_FOUND_MESSAGE, "citations": []}
        except json.JSONDecodeError:
            return {"found": False, "answer": NOT_FOUND_MESSAGE, "citations": []}


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _verify_excerpt_in_chunks(
    page_number: int, excerpt: str, chunks: list[DocumentChunk]
) -> bool:
    norm_excerpt = _normalize_for_match(excerpt)
    if not norm_excerpt:
        return False

    page_chunks = [c for c in chunks if c.page_number == page_number]
    if not page_chunks:
        return False

    excerpt_nums = _numeric_tokens(excerpt)

    for chunk in page_chunks:
        norm_chunk = _normalize_for_match(chunk.content)
        if norm_excerpt in norm_chunk:
            return True

        # Allow minor whitespace/pipe variations in table excerpts, while keeping all figures exact
        if excerpt_nums and not excerpt_nums.issubset(_numeric_tokens(chunk.content)):
            continue
        excerpt_tokens = set(_tokenize(excerpt))
        if excerpt_tokens:
            chunk_tokens = set(_tokenize(chunk.content))
            overlap = len(excerpt_tokens & chunk_tokens) / len(excerpt_tokens)
            if overlap >= 0.8:
                return True

    return False


class AnnualReportQAEngine:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        provider: LLMProvider,
        retriever: BM25ChunkRetriever | None = None,
    ) -> None:
        self.chunks = chunks
        self.provider = provider
        self.retriever = retriever if retriever is not None else BM25ChunkRetriever(chunks)

    def answer_question(self, question: str, top_k: int = 10) -> QAResponse:
        retrieved = self.retriever.retrieve(question, top_k=top_k)
        if not retrieved:
            return QAResponse(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                citations=[],
                provider=self.provider.provider_name,
                model=self.provider.model_name,
            )

        context_blocks = []
        for chunk in retrieved:
            context_blocks.append(
                f"--- [Page {chunk.page_number} | Section: {chunk.section} | Type: {chunk.chunk_type}] ---\n"
                f"{chunk.content}"
            )
        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"EXTRACTED ANNUAL REPORT CONTEXT:\n"
            + "\n\n".join(context_blocks)
        )

        raw_response = self.provider.generate_json(SYSTEM_PROMPT, user_prompt)
        payload = _extract_json_payload(raw_response)

        found = payload.get("found") is True
        raw_answer = payload.get("answer")
        answer = raw_answer.strip() if isinstance(raw_answer, str) else ""
        raw_citations = payload.get("citations", [])

        if not found or not answer or NOT_FOUND_MESSAGE.lower() in answer.lower():
            return QAResponse(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                citations=[],
                provider=self.provider.provider_name,
                model=self.provider.model_name,
            )

        retrieved_pages = {c.page_number for c in retrieved}
        verified_citations: list[Citation] = []

        if isinstance(raw_citations, list):
            for item in raw_citations:
                if not isinstance(item, dict):
                    continue
                page_num = item.get("page_number")
                if type(page_num) is not int or page_num < 1:
                    continue

                if page_num not in retrieved_pages:
                    continue

                raw_excerpt = item.get("excerpt")
                raw_section = item.get("section")
                if not isinstance(raw_excerpt, str) or not isinstance(raw_section, str):
                    continue
                excerpt = raw_excerpt.strip()
                section = raw_section.strip()
                if not excerpt or not section:
                    continue
                section_chunks = [
                    c for c in retrieved
                    if c.page_number == page_num
                    and _normalize_for_match(c.section) == _normalize_for_match(section)
                ]
                is_verified = _verify_excerpt_in_chunks(page_num, excerpt, section_chunks)
                if is_verified:
                    verified_citations.append(
                        Citation(
                            page_number=page_num,
                            section=section,
                            excerpt=excerpt,
                            verified=True,
                        )
                    )

        # Enforce strict audit trail: refuse if no citation can be verified in context
        if not verified_citations:
            return QAResponse(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                citations=[],
                provider=self.provider.provider_name,
                model=self.provider.model_name,
            )

        return QAResponse(
            question=question,
            answer=answer,
            citations=verified_citations,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
        )
