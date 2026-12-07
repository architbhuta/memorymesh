import json
from pathlib import Path

import pytest

from memorymesh.llm import LLM, LLMUnavailable

DATA = Path(__file__).resolve().parent.parent / "data"


class FakeLLM(LLM):
    """Scripted LLM for tests: responses are matched by substring of the prompt, in order added.

    FakeLLM().when("NEW:", {"action": "REPLACE"}) answers any prompt containing "NEW:".
    Unmatched prompts raise LLMUnavailable, like the real `none` provider, so tests also
    prove that code falls back correctly. `prompts` records everything that was asked.
    """

    def __init__(self):
        super().__init__("replay", cache_path="/nonexistent/llm_cache.json")
        self.rules: list[tuple[str, dict]] = []
        self.prompts: list[str] = []

    def when(self, substring: str, response: dict) -> "FakeLLM":
        self.rules.append((substring, response))
        return self

    def call_json(self, prompt: str) -> dict:
        self.prompts.append(prompt)
        for substring, response in self.rules:
            if substring in prompt:
                return response
        raise LLMUnavailable("FakeLLM has no scripted response")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture(scope="session")
def demo_facts():
    return json.loads((DATA / "demo_facts.json").read_text())


@pytest.fixture(scope="session")
def demo_questions():
    return json.loads((DATA / "demo_questions.json").read_text())
