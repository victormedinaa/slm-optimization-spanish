import pandas as pd
from datasets import Dataset, load_dataset
from typing import List, Dict
from transformers import PreTrainedTokenizer

class DataFactory:
    """
    Clase responsable de la ingesta, limpieza y formateo de datos.
    """
    
    @staticmethod
    def load_csv_dataset(file_path: str, test_size: float = 0.1, seed: int = 42):
        """Carga CSV y realiza split estratificado train/test."""
        print(f"📂 Loading dataset from {file_path}...")
        dataset = load_dataset("csv", data_files=file_path, split="train")
        
        # Split Train/Val
        dataset = dataset.train_test_split(test_size=test_size, seed=seed)
        print(f"✅ Data Loaded. Train: {len(dataset['train'])}, Test: {len(dataset['test'])}")
        return dataset

    @staticmethod
    def apply_chat_template(dataset: Dataset, tokenizer: PreTrainedTokenizer, input_col: str = "prompt", output_col: str = "response"):
        """
        Aplica el Chat Template oficial del tokenizador.
        Convierte filas raw en el formato: <|user|>...<|assistant|>...
        """
        def format_fn(example):
            messages = [
                {"role": "user", "content": str(example[input_col])},
                {"role": "assistant", "content": str(example[output_col])}
            ]
            # apply_chat_template devuelve el string completo formateado
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            return {"text": text}

        print("📝 Applying Chat Templates...")
        return dataset.map(format_fn)

    @staticmethod
    def tokenize_dataset(dataset: Dataset, tokenizer: PreTrainedTokenizer, max_length: int = 1024):
        """Tokeniza el dataset para el entrenamiento."""
        def tokenize_fn(examples):
            return tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
        
        print("🔢 Tokenizing dataset...")
        tokenized_ds = dataset.map(tokenize_fn, batched=True)
        # Limpiar columnas de texto para dejar solo tensores
        return tokenized_ds.remove_columns(["text", "prompt", "response"] if "prompt" in tokenized_ds.column_names else ["text"])

    @staticmethod
    def clean_generated_data(raw_response: str, strategy: str = "A") -> Dict[str, str]:
        """
        Parser heurístico para limpiar la salida del modelo Profesor.
        Extrae PREGUNTA y SOLUCIÓN/RESPUESTA.
        """
        try:
            # Lógica simple de parsing basada en las etiquetas del prompt
            parts = raw_response.split("PREGUNTA:")
            if len(parts) < 2: return None
            
            content = parts[1]
            
            if strategy == "A":
                split_key = "SOLUCIÓN:"
                if split_key not in content: return None
                q, a = content.split(split_key, 1)
                return {"prompt": q.strip(), "response": a.strip()}
            
            elif strategy == "B":
                # En estrategia B, queremos que el modelo aprenda a generar el pensamiento
                # Por tanto, el response incluye PENSAMIENTO + RESPUESTA
                # El prompt es solo la PREGUNTA
                if "PENSAMIENTO:" not in content: return None
                q, rest = content.split("PENSAMIENTO:", 1)
                return {"prompt": q.strip(), "response": f"PENSAMIENTO:{rest.strip()}"}
                
        except Exception as e:
            return None
        return None