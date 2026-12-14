"""Fixed zero-shot prompt templates, one per language.

The instruction is written in the language of the question and asks for a
last line in a fixed format, so the verifier can find the committed answer.
"""

from collections.abc import Mapping

from slm_es.config import Language

PROMPT_TEMPLATES: Mapping[Language, str] = {
    "es": (
        "Resuelve el siguiente problema de matemáticas. Razona paso a paso y termina "
        'con una línea con el formato "Respuesta final: <número>".\n\n'
        "Problema: {question}"
    ),
    "en": (
        "Solve the following math problem. Reason step by step and end with a line "
        'in the format "Final answer: <number>".\n\n'
        "Problem: {question}"
    ),
}


def render_prompt(question: str, language: Language) -> str:
    """Return the user message for ``question`` in ``language``."""
    return PROMPT_TEMPLATES[language].format(question=question)
