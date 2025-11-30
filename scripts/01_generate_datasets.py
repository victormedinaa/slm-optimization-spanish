import sys
import os
import argparse
import pandas as pd
from tqdm import tqdm
import logging

# Añadir directorio raíz al path para importar src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import ModelConfig, Prompts, Strategy
from src.model_manager import ModelManager
from src.data_factory import DataFactory

# Configuración de Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_samples(model_manager, model, tokenizer, strategy: str, num_samples: int):
    """Genera muestras válidas reintentando si el formato falla."""
    
    samples = []
    system_prompt = Prompts.STRATEGY_A_SYSTEM if strategy == Strategy.QUALITY.value else Prompts.STRATEGY_B_SYSTEM
    
    logger.info(f" Starting generation for Strategy: {strategy}")
    
    pbar = tqdm(total=num_samples, desc=f"Generating {strategy}")
    while len(samples) < num_samples:
        # Prompt genérico para incentivar diversidad
        user_prompt = "Genera un nuevo problema de razonamiento lógico o matemático complejo en español."
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Inferencia
        input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(model.device)
        
        try:
            outputs = model.generate(
                input_ids,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7, # Creatividad controlada
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
            
            response_text = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
            
            # Validación y Limpieza usando DataFactory
            clean_sample = DataFactory.clean_generated_data(response_text, strategy="A" if strategy == Strategy.QUALITY.value else "B")
            
            if clean_sample:
                samples.append(clean_sample)
                pbar.update(1)
            else:
                logger.debug(" Sample discarded due to format error.")
                
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            continue
            
    pbar.close()
    return pd.DataFrame(samples)

def main(output_dir: str, n_train: int, n_test: int):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Cargar Modelo Profesor (Llama-3-8B)
    mm = ModelManager()
    logger.info(f"Loading Teacher Model: {ModelConfig.TEACHER_MODEL_ID}")
    model, tokenizer = mm.load_base_model(ModelConfig.TEACHER_MODEL_ID, is_training=False)
    
    # 2. Generar Dataset A (Calidad)
    df_a = generate_samples(mm, model, tokenizer, Strategy.QUALITY.value, n_train)
    path_a = os.path.join(output_dir, "dataset_train_A.csv")
    df_a.to_csv(path_a, index=False)
    logger.info(f" Saved Dataset A to {path_a}")
    
    # 3. Generar Dataset B (Destilación)
    df_b = generate_samples(mm, model, tokenizer, Strategy.DISTILLATION.value, n_train)
    path_b = os.path.join(output_dir, "dataset_train_B.csv")
    df_b.to_csv(path_b, index=False)
    logger.info(f" Saved Dataset B to {path_b}")
    
    # 4. Generar Test Set (Usando Estrategia A para referencia estándar)
    # Nota: Idealmente se usaría otro modelo profesor para evitar contaminación, 
    # pero por simplicidad de script usamos el mismo aquí.
    df_test = generate_samples(mm, model, tokenizer, Strategy.QUALITY.value, n_test)
    path_test = os.path.join(output_dir, "dataset_test.csv")
    df_test.to_csv(path_test, index=False)
    logger.info(f" Saved Test Dataset to {path_test}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic datasets using Llama-3")
    parser.add_argument("--output_dir", type=str, default="data", help="Directory to save CSVs")
    parser.add_argument("--n_train", type=int, default=200, help="Samples per training strategy")
    parser.add_argument("--n_test", type=int, default=50, help="Samples for test set")
    args = parser.parse_args()
    
    main(args.output_dir, args.n_train, args.n_test)