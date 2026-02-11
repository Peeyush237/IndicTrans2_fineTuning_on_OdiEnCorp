# English to Odia Translation using IndicTrans2 (Fine-tuning)

This project fine-tunes the **IndicTrans2 1B** model (`ai4bharat/indictrans2-en-indic-1B`) for **English-to-Odia** translation using **LoRA (Low-Rank Adaptation)**. It leverages the Hugging Face `transformers` and `peft` libraries for efficient parameter-efficient fine-tuning.

## 📌 Project Overview
- **Base Model:** `ai4bharat/indictrans2-en-indic-1B`
- **Task:** Machine Translation (English → Odia)
- **Technique:** LoRA (PEFT)
- **Frameworks:** PyTorch, Transformers, PEFT, IndicTransToolkit
- **Metric:** BLEU Score (`sacrebleu`)

## 🛠️ Requirements & Installation
The project relies on a specific set of library versions ("Golden Combination") to ensure compatibility with `IndicTrans2`.

```bash
# Install core dependencies
pip install transformers==4.38.2
pip install accelerate==0.27.2
pip install peft==0.9.0
pip install huggingface-hub==0.23.0
pip install protobuf==3.20.3
pip install datasets sacrebleu evaluate torch

# Install IndicTransToolkit (Required for preprocessing)
pip install git+https://github.com/AI4Bharat/IndicTransToolkit.git
```

## 📂 Dataset Format
The project expects a dataset file named `train.final`.
- **Format:** Tab-separated values (TSV)
- **Columns:** The code expects 3 columns, where the 2nd is **English** and the 3rd is **Odia**.
- **Example:**
```text
source_id	But there is nothing hid, which shall not be manifested.	ତବେେ ଯାହା କିଛି ଲୁଚି ରହିଛି, ତାହା ସ୍ପଷ୍ଟ ହାଇୟିବେ
```

## 🚀 Training Setup
 The notebook performs the following steps:
1.  **Data Loading:** Loads `train.final`, samples 12,000 rows, and splits them into 8:2 train-validation sets.
2.  ** preprocessing:** Formats inputs with language tags: `eng_Latn ory_Orya {text}`.
3.  **LoRA Configuration:**
    *   Rank (`r`): 32
    *   Alpha (`lora_alpha`): 64
    *   Target Modules: `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`
4.  **Training Hyperparameters:**
    *   Batch Size: 8
    *   Learning Rate: `3e-4`
    *   Epochs: 3
    *   Precision: FP16 (Mixed Precision)

## 📊 Evaluation
The model is evaluated using the **BLEU** score implementation from `sacrebleu`.

> [!NOTE]
> Currently, the BLEU score is lower than expected due to script differences between the model's pre-training data and the specific script used in the fine-tuning dataset. Work is ongoing to align the scripts and improve performance.

## 📜 Acknowledgements
- [AI4Bharat](https://github.com/AI4Bharat) for the IndicTrans2 model.
- Hugging Face for the Transformers and PEFT libraries.
