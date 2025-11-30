import json
import re
from .config import Prompts

class JudgeEvaluator:
    """
    Clase que encapsula la lógica de evaluación usando un LLM como juez.
    """
    def __init__(self, judge_model, judge_tokenizer):
        self.model = judge_model
        self.tokenizer = judge_tokenizer
        self.device = judge_model.device

    def evaluate_reasoning(self, question: str, generated_answer: str) -> dict:
        """
        Envía la respuesta al juez y parsea la puntuación.
        """
        # Construir el prompt del juez
        prompt_text = Prompts.JUDGE_SYSTEM.replace("{prompt}", question).replace("{generated_answer}", generated_answer)
        
        messages = [{"role": "user", "content": prompt_text}]
        input_ids = self.tokenizer.apply_chat_template(messages, return_tensors="pt").to(self.device)

        # Generar veredicto
        output = self.model.generate(input_ids, max_new_tokens=128, do_sample=False)
        verdict = self.tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)

        return self._parse_verdict(verdict)

    def _parse_verdict(self, text: str) -> dict:
        """Extrae la puntuación numérica del texto del juez."""
        result = {"score": None, "raw_text": text}
        
        # Buscar patrón "Puntuación: X" o simplemente un número aislado
        match = re.search(r"Puntuación:\s*(\d+(\.\d+)?)", text, re.IGNORECASE)
        if match:
            try:
                score = float(match.group(1))
                # Normalizar a rango 0-10 por seguridad
                score = max(0, min(10, score))
                result["score"] = score
            except ValueError:
                pass
        return result