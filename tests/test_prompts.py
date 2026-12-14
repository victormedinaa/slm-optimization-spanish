import pytest

from slm_es.config import Language
from slm_es.prompts import render_prompt
from slm_es.verifier import Verdict, score_reply


@pytest.mark.parametrize(
    ("language", "marker"), [("es", "Respuesta final: <número>"), ("en", "Final answer: <number>")]
)
def test_prompt_asks_for_the_marker_the_verifier_reads(language: Language, marker: str) -> None:
    prompt = render_prompt("Q?", language)
    assert marker in prompt
    assert prompt.endswith("Q?")
    reply = marker.replace("<número>", "1.000").replace("<number>", "1,000")
    assert score_reply(reply, 1000, language).verdict == Verdict.CORRECT
