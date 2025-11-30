import torch
from typing import Tuple, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    PreTrainedTokenizer
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    prepare_model_for_kbit_training,
    PeftModel
)
from auto_gptq import AutoGPTQForCausalLM

class ModelManager:
    """
    Gestor centralizado para la carga y configuración de modelos LLM.
    Soporta: Carga en 4-bit (BnB), QLoRA Setup, Fusión de Adaptadores y Carga GPTQ.
    """
    
    def __init__(self, device_map: str = "auto"):
        self.device_map = device_map
        self.compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def get_bnb_config(self) -> BitsAndBytesConfig:
        """Configuración estándar para QLoRA (NF4 + Double Quant)."""
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    def load_base_model(self, model_id: str, is_training: bool = False) -> Tuple[AutoModelForCausalLM, PreTrainedTokenizer]:
        """
        Carga un modelo base optimizado para la memoria.
        Si is_training=True, prepara el modelo para k-bit training.
        """
        print(f" Loading Base Model: {model_id} (Training Mode: {is_training})...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        # Fix común: Llama-3 y Mistral a veces no tienen pad_token configurado
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = 'right' # Importante para generación, 'left' a veces da problemas en entrenamiento

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=self.get_bnb_config(),
            device_map=self.device_map,
            attn_implementation="eager", # Estabilidad sobre velocidad en T4
            trust_remote_code=True
        )

        if is_training:
            model = prepare_model_for_kbit_training(model)
            # Habilitar checkpointing para ahorrar VRAM
            model.gradient_checkpointing_enable() 
        
        return model, tokenizer

    def apply_lora(self, model, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        """Adjunta adaptadores LoRA al modelo base."""
        print(f"🛠️ Applying LoRA Adapters (r={r}, alpha={alpha})...")
        
        # Detectar módulos lineales automáticamente para aplicar LoRA a todo
        # Esto es clave para mejorar el rendimiento en QLoRA
        import bitsandbytes as bnb
        def find_all_linear_names(model):
            cls = bnb.nn.Linear4bit
            lora_module_names = set()
            for name, module in model.named_modules():
                if isinstance(module, cls):
                    names = name.split('.')
                    lora_module_names.add(names[0] if len(names) == 1 else names[-1])
            if 'lm_head' in lora_module_names: # needed for 16-bit
                lora_module_names.remove('lm_head')
            return list(lora_module_names)

        target_modules = find_all_linear_names(model)
        
        peft_config = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        return model

    def load_model_for_inference(self, base_model_id: str, adapter_path: str = None, is_gptq: bool = False):
        """
        Carga modelos para inferencia/evaluación.
        Soporta:
        1. Modelo Base + Adaptador LoRA (Carga Dinámica)
        2. Modelo ya cuantizado (GPTQ)
        """
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

        if is_gptq:
            print(f"⚡ Loading GPTQ Quantized Model from {base_model_id}...")
            model = AutoGPTQForCausalLM.from_quantized(
                base_model_id,
                device_map=self.device_map,
                use_safetensors=True,
                trust_remote_code=True
            )
        else:
            print(f" Loading Model in 4-bit + Adapter: {adapter_path}...")
            # Cargar base en 4-bit
            model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                quantization_config=self.get_bnb_config(),
                device_map=self.device_map,
                trust_remote_code=True
            )
            # Adjuntar adaptador si existe
            if adapter_path:
                model = PeftModel.from_pretrained(model, adapter_path)
        
        return model, tokenizer