import tempfile
import unittest
from pathlib import Path

import numpy as np

from deep_research_agent.config import Settings
from deep_research_agent.evals.metrics import _jsonable
from deep_research_agent.ingestion.loader import load_documents
from deep_research_agent.llm.client import OfflineLLM, build_llm
from deep_research_agent.agents.nodes import _parse_critique


class ProjectBugFixTests(unittest.TestCase):
    def test_empty_document_directory_returns_no_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            chunks = load_documents(Path(directory), chunk_size=500, overlap=50)
        self.assertEqual(chunks, [])

    def test_missing_api_key_uses_offline_llm(self) -> None:
        settings = Settings(openai_api_key=None)
        llm = build_llm(settings)
        self.assertIsInstance(llm, OfflineLLM)

    def test_numpy_array_is_json_serializable(self) -> None:
        result = _jsonable({"scores": np.asarray([0.25, 0.75], dtype="float32")})
        self.assertEqual(result, {"scores": [0.25, 0.75]})

    def test_numpy_scalar_is_json_serializable(self) -> None:
        result = _jsonable({"score": np.float32(0.75)})
        self.assertAlmostEqual(result["score"], 0.75)

    def test_invalid_critique_json_does_not_revise(self) -> None:
        critique = _parse_critique("This is not JSON")
        self.assertFalse(critique.needs_revision)


if __name__ == "__main__":
    unittest.main()
