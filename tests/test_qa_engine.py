import json
import unittest

from project2_annual_report_qa.chunker import DocumentChunk
from project2_annual_report_qa.llm_provider import LLMProvider
from project2_annual_report_qa.qa_engine import (
    AnnualReportQAEngine, NOT_FOUND_MESSAGE, _extract_json_payload,
)

class StaticProvider(LLMProvider):
    provider_name = "test"
    model_name = "static"
    def __init__(self, response):
        self.response = response
    def generate_json(self, system_prompt, user_prompt):
        return self.response

CHUNK = DocumentChunk("c1", 4, "Consolidated statement", "table",
                      "| Revenue | 100 | -20 |\n| Profit | 10 | 5 |")

def response(**overrides):
    data = {"found": True, "answer": "Revenue was 100.",
            "citations": [{"page_number": 4, "section": CHUNK.section,
                           "excerpt": "| Revenue | 100 | -20 |"}]}
    data.update(overrides)
    return data

def answer(data):
    raw = data if isinstance(data, str) else json.dumps(data)
    return AnnualReportQAEngine([CHUNK], StaticProvider(raw)).answer_question("Revenue")

class QAEngineTests(unittest.TestCase):
    def test_valid_response(self):
        result = answer(response())
        self.assertEqual(result.answer, "Revenue was 100.")
        self.assertEqual(result.citations[0].page_number, 4)

    def test_non_object_json_abstains(self):
        for raw in ("null", "[]", "42", "true", '"text"'):
            with self.subTest(raw=raw):
                self.assertEqual(answer(raw).answer, NOT_FOUND_MESSAGE)

    def test_fenced_json_remains_supported(self):
        self.assertTrue(_extract_json_payload("```json\n" + json.dumps(response()) + "\n```")["found"])

    def test_false_like_strings_and_non_string_answers_abstain(self):
        for data in (response(found="false"), response(found=1), response(answer=100),
                     response(answer={"value": 100})):
            with self.subTest(data=data):
                self.assertEqual(answer(data).answer, NOT_FOUND_MESSAGE)

    def test_wrong_section_or_noninteger_page_abstains(self):
        for page, section in ((4.0, CHUNK.section), ("4", CHUNK.section),
                              (True, CHUNK.section), (4, "Invented section")):
            with self.subTest(page=page, section=section):
                data = response(citations=[{"page_number": page, "section": section,
                                            "excerpt": "| Revenue | 100 | -20 |"}])
                self.assertEqual(answer(data).answer, NOT_FOUND_MESSAGE)

    def test_reordered_or_invented_quote_abstains(self):
        for excerpt in ("| Revenue | -20 | 100 |", "| Revenue | 100 | 20 |"):
            with self.subTest(excerpt=excerpt):
                data = response(citations=[{"page_number": 4, "section": CHUNK.section,
                                            "excerpt": excerpt}])
                self.assertEqual(answer(data).answer, NOT_FOUND_MESSAGE)

    def test_markdown_pipe_spacing_is_accepted(self):
        data = response(citations=[{"page_number": 4, "section": CHUNK.section,
                                    "excerpt": "|Revenue|100|-20|"}])
        self.assertEqual(answer(data).answer, "Revenue was 100.")

    def test_uncited_or_wrong_sign_figures_abstain(self):
        for claim in ("Revenue was 999.", "Revenue was 20."):
            with self.subTest(claim=claim):
                self.assertEqual(answer(response(answer=claim)).answer, NOT_FOUND_MESSAGE)

    def test_exact_signed_figure_is_accepted(self):
        self.assertEqual(answer(response(answer="Cited figure was -20.")).answer,
                         "Cited figure was -20.")

