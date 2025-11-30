import sys
import os
import argparse
import logging
import torch
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import ModelConfig, TrainingConfig
from src.model_manager import ModelManager
from src.data_factory import DataFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(model_key: str, dataset_path: str, output_dir: str):
    # 1. Configuración Inicial
    model_id = ModelConfig.STUDENT_MODELS.get(model_key)
    if not model_id:
        raise ValueError(f"Model key '{model_key}' not found in config. Available: {list(ModelConfig.STUDENT_MODELS.keys())}")
    
    logger.info(f"🚀 Starting Fine-Tuning for {model_id} on {dataset_path}")
    
    # 2. Cargar Modelo y Tokenizer
    mm = ModelManager()
    model, tokenizer = mm.load_base_model(model_id, is_training=True)
    
    # 3. Preparar Datos
    # Cargar CSV -> Aplicar Chat Template -> Tokenizar
    raw_dataset = DataFactory.load_csv_dataset(dataset_path)
    formatted_dataset = DataFactory.apply_chat_template(raw_dataset, tokenizer)
    tokenized_dataset = DataFactory.tokenize_dataset(formatted_dataset, tokenizer, TrainingConfig.MAX_SEQ_LENGTH)
    
    logger.info(f"Dataset Shapes - Train: {tokenized_dataset['train'].shape}, Test: {tokenized_dataset['test'].shape}")
    
    # 4. Configurar LoRA
    model = mm.apply_lora(
        model, 
        r=TrainingConfig.LORA_R, 
        alpha=TrainingConfig.LORA_ALPHA, 
        dropout=TrainingConfig.LORA_DROPOUT
    )
    
    # 5. Configurar Argumentos de Entrenamiento (Optimizados para T4 16GB)
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=TrainingConfig.BATCH_SIZE,
        gradient_accumulation_steps=TrainingConfig.GRAD_ACCUMULATION,
        warmup_steps=10,
        max_steps=-1, # Usar épocas
        num_train_epochs=TrainingConfig.NUM_EPOCHS,
        learning_rate=TrainingConfig.LEARNING_RATE,
        fp16=False,
        bf16=torch.cuda.is_bf16_supported(), # Auto-detectar BF16
        logging_steps=10,
        optim=TrainingConfig.OPTIMIZER,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none" # Desactivar WandB/Tensorboard para simplicidad
    )
    
    # 6. Iniciar Trainer
    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        args=training_args,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )
    
    logger.info(" Training Started...")
    trainer.train()
    
    # 7. Guardar Adaptadores Finales
    final_path = os.path.join(output_dir, "final_adapter")
    trainer.model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f" Training Complete. Adapter saved to {final_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Model key (mistral, phi3, qwen2)")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--output", type=str, required=True, help="Output directory for checkpoints")
    args = parser.parse_args()
    
    main(args.model, args.data, args.output)