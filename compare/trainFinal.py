import os
import torch
import numpy as np
import pandas as pd
import glob
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# --- RTX 3090 SPEED HACKS ---
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ==========================================
# 1. CLEAN & PREPARE DATA
# ==========================================
def prepare_data():
    def clean_df(file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing file: {file_path}")
        df = pd.read_csv(file_path)
        df = df.dropna(subset=['thai', 'myanmar'])
        df['thai'] = df['thai'].astype(str)
        df['myanmar'] = df['myanmar'].astype(str)
        return df[['thai', 'myanmar']]

    base_path = "data/processed"
    print(f"Loading data from {base_path}...")
    
    return DatasetDict({
        "train": Dataset.from_pandas(clean_df(f'{base_path}/train.csv')),
        "test": Dataset.from_pandas(clean_df(f'{base_path}/test.csv')),
        "validation": Dataset.from_pandas(clean_df(f'{base_path}/valid.csv'))
    })

# ==========================================
# 2. METRICS
# ==========================================
def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple): preds = preds[0]
    mask = labels != -100
    labels_flat = labels[mask]
    preds_flat = preds[mask]
    correct = (preds_flat == labels_flat).sum()
    total = mask.sum()
    return {"accuracy": float(correct / total) if total > 0 else 0}

# ==========================================
# 3. INDIVIDUAL MODEL TRAINER (FIXED FOR 1.3B/mBART)
# ==========================================
def train_specific_model(model_path, model_name, raw_datasets):
    save_path = f"./results/{model_name}"
    checkpoint_dir = f"{save_path}/checkpoints"
    log_file = f"{save_path}/{model_name}_epoch_log.csv"

    # AUTO-SKIP IF FINISHED
    if os.path.exists(log_file):
        try:
            df_check = pd.read_csv(log_file)
            if len(df_check) >= 5:
                print(f"\n>>> Model {model_name} already trained. Skipping...")
                return
        except: pass

    print(f"\n{'='*30}\nSTARTING/RESUMING TRAINING: {model_name}\n{'='*30}")
    os.makedirs(save_path, exist_ok=True)

    src_code, tgt_code = ("th_TH", "my_MM") if "mBART" in model_name else ("tha_Thai", "mya_Mymr")
    tokenizer = AutoTokenizer.from_pretrained(model_path, src_lang=src_code, tgt_lang=tgt_code)
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True 
    )

    use_peft = "1_3B" in model_name or "mBART" in model_name
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        quantization_config=bnb_config if use_peft else None,
        device_map="auto" if use_peft else None
    )

    if use_peft:
        # THE FIX: Order of operations for PEFT/Quantized training
        model.gradient_checkpointing_enable()
        model = prepare_model_for_kbit_training(model)
        
        peft_config = LoraConfig(
            r=16, 
            lora_alpha=32, 
            target_modules=["q_proj", "v_proj"], 
            lora_dropout=0.05, 
            bias="none", 
            task_type="SEQ_2_SEQ_LM"
        )
        model = get_peft_model(model, peft_config)
        
        # MANUAL GRADIENT FORCING: Required to fix "does not have a grad_fn"
        for name, module in model.named_modules():
            if "embed_tokens" in name or "shared" in name:
                module.weight.requires_grad_(True)
        
        model.enable_input_require_grads()
        print(f"LoRA adapters added and manual gradient paths forced for {model_name}")
    else:
        model.to("cuda")

    tokenized_ds = raw_datasets.map(
        lambda b: tokenizer(b["thai"], text_target=b["myanmar"], max_length=128, truncation=True), 
        batched=True, remove_columns=["thai", "myanmar"], num_proc=4
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_dir,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=8,
        learning_rate=2e-5,
        num_train_epochs=5,
        optim="adamw_bnb_8bit",
        tf32=True,
        group_by_length=True,
        dataloader_num_workers=4,
        fp16=True,
        predict_with_generate=True,
        generation_max_length=128,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none"
    )

    model.config.use_cache = False 

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer, 
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        compute_metrics=compute_metrics
    )

    # AUTO-RESUME LOGIC
    resume_checkpoint = None
    if os.path.isdir(checkpoint_dir):
        checkpoints = [os.path.join(checkpoint_dir, d) for d in os.listdir(checkpoint_dir) if "checkpoint-" in d]
        if checkpoints:
            resume_checkpoint = max(checkpoints, key=os.path.getmtime)
            print(f"Found checkpoint! Resuming from: {resume_checkpoint}")

    trainer.train(resume_from_checkpoint=resume_checkpoint)
    
    # LOG PROCESSING
    history = trainer.state.log_history
    df_train = pd.DataFrame([l for l in history if "loss" in l and "eval_loss" not in l])
    df_eval = pd.DataFrame([l for l in history if "eval_loss" in l])
    
    if not df_train.empty and not df_eval.empty:
        df_train['epoch'] = df_train['epoch'].round().astype(int)
        df_eval['epoch'] = df_eval['epoch'].round().astype(int)
        full_log = pd.merge(df_train[['epoch', 'loss']], df_eval[['epoch', 'eval_loss', 'eval_accuracy']], on='epoch')
        full_log.to_csv(log_file, index=False)
    
    trainer.save_model(f"{save_path}/best_model_files")
    
    # CLEANUP
    del model, trainer, tokenizer
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

# ==========================================
# 4. REPORTER & MAIN
# ==========================================
def generate_final_report():
    log_files = glob.glob("./results/*/*_epoch_log.csv")
    summary = []
    for log in log_files:
        df = pd.read_csv(log)
        if not df.empty:
            best = df.sort_values('eval_accuracy', ascending=False).iloc[0]
            summary.append({
                "Model": log.split('/')[-2],
                "Best_Epoch": best['epoch'],
                "Train_Loss": round(best['loss'], 4),
                "Val_Loss": round(best['eval_loss'], 4),
                "Val_Acc": round(best['eval_accuracy'], 4)
            })
    if summary:
        sdf = pd.DataFrame(summary).sort_values('Val_Acc', ascending=False)
        sdf.to_csv("./results/final_comparison_summary.csv", index=False)
        print("\n--- FINAL DISSERTATION SUMMARY ---\n", sdf.to_string(index=False))

if __name__ == "__main__":
    try:
        my_datasets = prepare_data()
        models_to_train = [
            ("facebook/nllb-200-distilled-600M", "NLLB_600M"),
            ("facebook/nllb-200-distilled-1.3B", "NLLB_1_3B"),
            ("facebook/mbart-large-50-many-to-many-mmt", "mBART_50")
        ]
        for path, name in models_to_train:
            try:
                train_specific_model(path, name, my_datasets)
            except Exception as e:
                print(f"CRITICAL ERROR in {name}: {e}")
                continue
        generate_final_report()
    except Exception as e:
        print(f"Pipeline error: {e}")