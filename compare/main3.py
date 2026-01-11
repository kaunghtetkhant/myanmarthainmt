import os
import time
import torch
import numpy as np
import pandas as pd
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig  # New for memory optimization
)
from datasets import Dataset
from sacrebleu.metrics import BLEU, CHRF

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODELS_TO_COMPARE = [
    {"name": "nllb-600M", "path": "facebook/nllb-200-distilled-600M"},
    {"name": "nllb-1.3B", "path": "facebook/nllb-200-distilled-1.3B"},
    {"name": "mBART-50",  "path": "facebook/mbart-large-50-many-to-many-mmt"}
]

# Quantization config for the 1.3B and mBART models
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

SOURCE_LANG = "tha_Thai" 
TARGET_LANG = "mya_Mymr" 
RESULTS_DIR = "./results"
os.makedirs(f"{RESULTS_DIR}/tables", exist_ok=True)

# ==========================================
# 2. DATA LOADING
# ==========================================
def get_dataset():
    data = {
        "thai": ["สวัสดีครับ", "กินข้าวหรือยัง", "ไปโรงพยาบาล"] * 40,
        "myanmar": ["မင်္ဂလာပါ", "ထမင်းစားပြီးပြီလား", "ဆေးရုံသွားမယ်"] * 40
    }
    df = pd.DataFrame(data)
    return Dataset.from_pandas(df).train_test_split(test_size=0.2, seed=42)

# ==========================================
# 3. COMPARISON LOOP
# ==========================================
comparison_data = []
dataset = get_dataset()

for m_info in MODELS_TO_COMPARE:
    print(f"\n>>> STARTING EVALUATION: {m_info['name']} <<<")
    
    # 1. Load Model with Memory Optimization
    tokenizer = AutoTokenizer.from_pretrained(m_info['path'], src_lang=SOURCE_LANG, tgt_lang=TARGET_LANG)
    
    # Use quantization only for large models to save VRAM
    use_quant = True if "1.3B" in m_info['name'] or "mbart" in m_info['name'].lower() else False
    
    model = AutoModelForSeq2SeqLM.from_pretrained(
        m_info['path'],
        quantization_config=bnb_config if use_quant else None,
        device_map="auto" if use_quant else None
    )
    if not use_quant:
        model = model.to("cuda")

    # 2. Preprocess
    def preprocess_fn(examples):
        inputs = tokenizer(examples["thai"], max_length=128, truncation=True)
        labels = tokenizer(text_target=examples["myanmar"], max_length=128, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized_data = dataset.map(preprocess_fn, batched=True, remove_columns=dataset["train"].column_names)

    # 3. Training Args with Memory Savings
    args = Seq2SeqTrainingArguments(
        output_dir=f"./tmp_{m_info['name']}",
        eval_strategy="epoch",
        per_device_train_batch_size=2,      # Reduced batch size for safety
        gradient_accumulation_steps=4,     # Keeps effective batch size at 8
        gradient_checkpointing=True,       # CRITICAL: Saves VRAM during backprop
        learning_rate=2e-5,
        num_train_epochs=1, 
        predict_with_generate=True,
        fp16=True, 
        report_to="none",
        save_total_limit=1
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model)
    )

    # 4. Train & Evaluate
    trainer.train()
    inf_start = time.time()
    predictions = trainer.predict(tokenized_data["test"])
    inf_end = time.time()

    # Process results (Handle -100)
    preds = np.where(predictions.predictions != -100, predictions.predictions, tokenizer.pad_token_id)
    labels = np.where(predictions.label_ids != -100, predictions.label_ids, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Calculate Metrics
    bleu = BLEU().corpus_score(decoded_preds, [decoded_labels]).score
    latency = (inf_end - inf_start) / len(decoded_preds) * 1000

    comparison_data.append({
        "Model": m_info['name'],
        "BLEU": round(bleu, 2),
        "Latency_ms": round(latency, 2),
        "Quantized": "Yes" if use_quant else "No"
    })

    # CLEANUP: Crucial to clear GPU before next model
    del model
    del trainer
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

# 4. Save Final Comparison
pd.DataFrame(comparison_data).to_csv(f"{RESULTS_DIR}/tables/final_comparison.csv", index=False)
print("\n--- FINAL DISSERTATION REPORT ---")
print(pd.DataFrame(comparison_data).to_string())