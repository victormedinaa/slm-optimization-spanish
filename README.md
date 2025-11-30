# Optimization of Small Language Models for Reasoning in Spanish


The project addresses the efficiency gap in Large Language Models (LLMs) by focusing on **Small Language Models (SLMs)**. Specifically, it explores how to build capable reasoning agents in the Spanish language using consumer-grade hardware (GPUs with 16GB VRAM or less).

It implements a comparative study between two data-centric strategies:
1.  **Quality-First:** Using pedagogically curated data (textbook style).
2.  **Reasoning Distillation:** Using Chain-of-Thought (CoT) traces distilled from a larger teacher model.

## Research Context

Training massive models like GPT-4 or Llama-3-70B is computationally prohibitive for most researchers. This project proves that smaller architectures (specifically 7B parameters) can achieve high reasoning performance if fine-tuned correctly.

We utilized **QLoRA** for memory-efficient training and **GPTQ** for 4-bit post-training quantization to ensure the final models are deployment-ready.

## Key Results

The experiments compared Phi-3, Qwen2, and Mistral-7B architectures. The final results, validated using an LLM-as-a-Judge protocol, yielded the following insights:

| Strategy | Architecture | Reasoning Density | Accuracy (Spanish) | Storage Size |
| :--- | :--- | :---: | :---: | :---: |
| **Distillation (CoT)** | **Mistral-7B** | **High (90.5%)** | **61.9%** | **4.5 GB** |
| Quality (Textbook) | Mistral-7B | Medium (72.4%) | 61.9% | 4.5 GB |
| Base Model | Mistral-7B | Low | 38.3% | 14.5 GB |

**Main Findings:**
*   **Mistral-7B** proved to be the most robust architecture for Spanish reasoning tasks.
*   The **Distillation Strategy** (Strategy B) is superior for explainability. It forces the model to "think aloud," making the reasoning process transparent without sacrificing accuracy compared to the direct answer strategy.
*   **Quantization (GPTQ)** reduced the model size by ~65% with negligible performance degradation.

## Repository Structure

The codebase is modular and organized to follow the experimental pipeline:

*   `src/`: Contains the core logic (Model management, Data processing, Inference engine).
    *   `config.py`: Centralized configuration for hyperparameters and prompts.
    *   `model_manager.py`: Handles 4-bit loading, QLoRA setup, and adapter merging.
*   `scripts/`: Executable scripts representing the phases of the project (Generation -> Training -> Optimization -> Evaluation).
*   `notebooks/`: Jupyter notebooks for interactive demos and visualization.

## Setup and Installation

This project relies on the Hugging Face ecosystem. A GPU with at least 15GB of VRAM (e.g., NVIDIA T4, RTX 3090, or A10G) is required for training.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/victormedinaa/slm-optimization-spanish.git
    cd slm-optimization-spanish
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```

3.  **Hugging Face Login:**
    You need access to gated models (like Llama-3).
    ```bash
    huggingface-cli login
    ```

## Usage Pipeline

To replicate the experiments, run the scripts in the following order:

**1. Generate Synthetic Data**
Uses Llama-3-8B to create the training datasets based on the defined strategies.
```bash
python scripts/01_generate_datasets.py --n_train 200 --output_dir data/
```

**2. Fine-tune the Model (QLoRA)**
Trains the model using 4-bit quantization and LoRA adapters to ensure memory efficiency on consumer GPUs.
```bash
python scripts/02_train_qlora.py --model mistral --data data/dataset_train_B.csv --output adapters/mistral_cot
```

**3. Quantize for Deployment**
Merges the trained LoRA adapter with the base model and applies GPTQ quantization to compress the final artifact to 4-bits.
```bash
python scripts/03_quantize_model.py --base_model mistral --adapter adapters/mistral_cot --output final_models/mistral_gptq --calib_data data/dataset_train_B.csv
```

**4. Evaluate**
Runs the full evaluation suite, generating inference responses and using the Llama-3 Judge to score reasoning quality.
```bash
python scripts/04_evaluate_models.py --model final_models/mistral_gptq --test_data data/dataset_test.csv --gptq
```

