import os
from dataclasses import dataclass
from enum import Enum

class Strategy(Enum):
    QUALITY = "A_Calidad"
    DISTILLATION = "B_Destilacion"

@dataclass
class ModelConfig:
    # IDs de Hugging Face
    TEACHER_MODEL_ID: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    
    # Modelos Estudiante soportados
    STUDENT_MODELS = {
        "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
        "phi3": "microsoft/Phi-3-mini-4k-instruct",
        "qwen2": "Qwen/Qwen2-7B-Instruct"
    }

@dataclass
class TrainingConfig:
    # Hiperparámetros de LoRA
    LORA_R: int = 8
    LORA_ALPHA: int = 16
    LORA_DROPOUT: float = 0.05
    TARGET_MODULES: list = None # Se define dinámicamente según el modelo
    
    # Hiperparámetros de Entrenamiento
    LEARNING_RATE: float = 2e-4
    BATCH_SIZE: int = 1
    GRAD_ACCUMULATION: int = 8
    NUM_EPOCHS: int = 3
    MAX_SEQ_LENGTH: int = 1024
    OPTIMIZER: str = "paged_adamw_8bit" # Clave para T4 (16GB VRAM)

@dataclass
class Prompts:
    # Estrategia A: Calidad / Libro de Texto
    STRATEGY_A_SYSTEM: str = (
        "Eres un experto creando material educativo de alta calidad. Tu tarea es "
        "generar un problema y su solución de forma clara, concisa y pedagógica. "
        "La solución no debe ser solo la respuesta, sino una explicación que ayude "
        "a entender el razonamiento.\n"
        "Formato de salida OBLIGATORIO:\n"
        "PREGUNTA: [Aquí el enunciado del problema]\n"
        "SOLUCIÓN: [Aquí la explicación detallada]"
    )

    # Estrategia B: Destilación de Razonamiento (Chain of Thought)
    STRATEGY_B_SYSTEM: str = (
        "Eres un asistente de IA que razona en voz alta. Tu tarea es generar un "
        "problema y luego resolverlo mostrando tu cadena de pensamiento paso a paso.\n"
        "Formato de salida OBLIGATORIO:\n"
        "PREGUNTA: [Aquí el enunciado del problema]\n"
        "PENSAMIENTO: [Aquí tu razonamiento paso a paso]\n"
        "RESPUESTA: [Aquí la respuesta final y concisa]"
    )

    # Prompt para el Juez LLM
    JUDGE_SYSTEM: str = (
        "Eres un profesor de lógica y un evaluador experto. Tu única tarea es evaluar "
        "la CALIDAD DEL PROCESO DE RAZONAMIENTO de la 'Respuesta Generada'.\n"
        "Ignora completamente si la respuesta final es correcta o no. Céntrate solo en los pasos intermedios.\n"
        "Evalúa:\n"
        "1. Coherencia: ¿Los pasos siguen un orden lógico?\n"
        "2. Validez: ¿Hay saltos lógicos o suposiciones incorrectas?\n"
        "3. Claridad: ¿Es el razonamiento fácil de seguir y entender?\n\n"
        "Asigna una puntuación de 1 a 10. Responde ÚNICAMENTE con el siguiente formato:\n"
        "Puntuación: [Número]"
    )