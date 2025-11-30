import sys
import os
import argparse
import logging
import json
import torch
from tqdm import tqdm
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import ModelConfig
from src.model_manager import ModelManager
from src.inference import InferenceEngine
from src.evaluator import JudgeEvaluator
from src.data_factory import DataFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(model_path: str, test_data_path: str, output_file: str, use_gptq: bool, self_consistency: bool):
    
    # 1. Cargar Modelo a Evaluar (Estudiante)
    mm = ModelManager()
    logger.info(f"🎓 Loading Student Model from {model_path} (GPTQ: {use_gptq})...")
    # Nota: Si es GPTQ, model_path es el directorio del modelo. Si no, es base+adapter.
    # Aquí asumimos modelo completo (merged o gptq)
    student_model, student_tokenizer = mm.load_model_for_inference(model_path, is_gptq=use_gptq)
    inference_engine = InferenceEngine(student_model, student_tokenizer)
    
    # 2. Cargar Juez (Llama-3-8B)
    # Necesitamos liberar VRAM si es posible o usar otra GPU. En Kaggle T4, esto es difícil simultáneamente.
    # Estrategia: Generar todas las respuestas primero, luego descargar modelo, cargar juez y evaluar.
    
    # --- FASE 1: GENERACIÓN ---
    logger.info(" Phase 1: Generating Responses...")
    dataset = DataFactory.load_csv_dataset(test_data_path)["test"] # Usar split de test
    results = []
    
    for row in tqdm(dataset):
        prompt = row["prompt"]
        
        if self_consistency:
            # Self-Consistency (N=5)
            sc_result = inference_engine.generate_self_consistency(prompt, n_samples=5)
            response = sc_result["final_answer"]
            metadata = sc_result # Guardar detalles de votación
        else:
            # Greedy Standard
            response = inference_engine.generate_response(prompt, do_sample=False)
            metadata = {}
            
        results.append({
            "prompt": prompt,
            "generated_response": response,
            "reference": row.get("response", ""),
            "metadata": metadata
        })
    
    # Liberar memoria del estudiante
    del student_model
    del inference_engine
    torch.cuda.empty_cache()
    
    # --- FASE 2: EVALUACIÓN CON JUEZ ---
    logger.info(" Phase 2: Judge Evaluation...")
    judge_model, judge_tokenizer = mm.load_base_model(ModelConfig.TEACHER_MODEL_ID, is_training=False)
    evaluator = JudgeEvaluator(judge_model, judge_tokenizer)
    
    final_scores = []
    for res in tqdm(results):
        eval_result = evaluator.evaluate_reasoning(res["prompt"], res["generated_response"])
        res["evaluation"] = eval_result
        if eval_result["score"] is not None:
            final_scores.append(eval_result["score"])
            
    # Calcular métricas globales
    avg_score = sum(final_scores) / len(final_scores) if final_scores else 0
    logger.info(f" Average Reasoning Score: {avg_score:.2f} / 10")
    
    # Guardar resultados
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"metrics": {"avg_score": avg_score}, "details": results}, f, indent=2, ensure_ascii=False)
    logger.info(f" Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to model directory")
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--output", type=str, default="results.json")
    parser.add_argument("--gptq", action="store_true", help="Set flag if model is GPTQ")
    parser.add_argument("--self_consistency", action="store_true", help="Enable Self-Consistency inference")
    args = parser.parse_args()
    
    main(args.model, args.test_data, args.output, args.gptq, args.self_consistency)