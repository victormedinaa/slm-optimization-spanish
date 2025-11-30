import sys
import os
import argparse
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.config import ModelConfig
from src.data_factory import DataFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(base_model_key: str, adapter_path: str, output_dir: str, calib_data_path: str):
    base_model_id = ModelConfig.STUDENT_MODELS[base_model_key]
    
    # 1. Cargar Modelo Base en FP16 (Necesario para fusión, cuidado con la RAM)
    # Nota: En Colab/Kaggle, esto puede requerir reiniciar el kernel antes de ejecutar
    logger.info(" Loading Base Model in FP16 for merging...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 2. Cargar y Fusionar Adaptador
    logger.info(f" Merging LoRA Adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload() # Fusión física de pesos
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    # 3. Preparar Datos de Calibración
    # GPTQ necesita ver datos reales para minimizar el error de cuantización
    logger.info(" Preparing Calibration Data...")
    raw_dataset = DataFactory.load_csv_dataset(calib_data_path)
    # Usamos solo una muestra de 128 ejemplos para calibrar
    calib_data = [tokenizer(x["prompt"]) for x in raw_dataset["train"].select(range(min(128, len(raw_dataset["train"]))))]
    
    # 4. Configurar e Iniciar Quantización GPTQ
    quantize_config = BaseQuantizeConfig(
        bits=4,             # 4-bit quantization
        group_size=128,     # Tamaño de grupo estándar
        desc_act=False      # False es más rápido, True es más preciso
    )
    
    logger.info("⚡ Starting GPTQ Quantization...")
    # Necesitamos mover el modelo a AutoGPTQ. 
    # Dado que ya está cargado, lo pasamos directamente si la librería lo soporta, 
    # o usamos el flujo de cuantización. Para asegurar compatibilidad, guardamos temporalmente o usamos el flujo directo.
    # Aquí usamos el flujo directo sobre los pesos en memoria.
    
    quantizer = AutoGPTQForCausalLM.from_pretrained(
        base_model_id, 
        quantization_config=quantize_config
    )
    # Hack: Asignamos el modelo fusionado al cuantizador
    quantizer.model = model 
    
    quantizer.quantize(calib_data)
    
    # 5. Guardar Modelo Cuantizado
    logger.info(f" Saving Quantized Model to {output_dir}...")
    quantizer.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(" Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--calib_data", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    
    main(args.base_model, args.adapter, args.output, args.calib_data)