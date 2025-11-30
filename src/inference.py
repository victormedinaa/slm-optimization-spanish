import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from collections import Counter
import re
from typing import List, Any

class InferenceEngine:
    """
    Motor para ejecutar inferencias, tanto greedy como avanzadas (Self-Consistency).
    """
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.device

    def generate_response(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.1, do_sample: bool = False) -> str:
        """Generación estándar (Greedy por defecto o Sampling suave)."""
        
        messages = [{"role": "user", "content": prompt}]
        input_ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decodificar solo la respuesta nueva
        response = self.tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
        return response.strip()

    def generate_self_consistency(self, prompt: str, n_samples: int = 5) -> dict:
        """
        Implementación de Self-Consistency (Wang et al., 2022).
        Genera N caminos de razonamiento y vota por la respuesta final.
        """
        generated_paths = []
        extracted_answers = []

        # 1. Generar N muestras con alta temperatura
        for _ in range(n_samples):
            # Usamos temperatura más alta (0.7) para fomentar diversidad en el razonamiento
            path = self.generate_response(prompt, temperature=0.7, do_sample=True)
            generated_paths.append(path)
            
            # 2. Extraer respuesta final (Heurística simple: buscar número final o texto tras 'RESPUESTA:')
            # Nota: Esto debería adaptarse al dominio del problema. Aquí asumimos numérico o clasificación.
            answer = self._extract_final_answer(path)
            extracted_answers.append(answer)

        # 3. Votación Mayoritaria (Majority Voting)
        # Filtramos None (no se pudo extraer respuesta)
        valid_answers = [ans for ans in extracted_answers if ans is not None]
        
        if not valid_answers:
            final_consensus = "No consensus"
        else:
            final_consensus = Counter(valid_answers).most_common(1)[0][0]

        return {
            "final_answer": final_consensus,
            "all_paths": generated_paths,
            "votes": dict(Counter(valid_answers))
        }

    def _extract_final_answer(self, text: str) -> str:
        """Intenta extraer la conclusión final del texto generado."""
        # Intento 1: Buscar etiqueta explicita si el modelo fue entrenado con Estrategia B
        if "RESPUESTA:" in text:
            return text.split("RESPUESTA:")[-1].strip()
        
        # Intento 2: Buscar el último número (para problemas matemáticos)
        numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
        if numbers:
            return numbers[-1]
            
        return None