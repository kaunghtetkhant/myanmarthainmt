from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

def get_training_args(output_dir, epochs=3):
    return Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        
        # --- Crucial for Epoch-based Loss Curves ---
        logging_strategy="epoch",      # Log training loss every epoch
        evaluation_strategy="epoch",   # Run validation every epoch
        save_strategy="epoch",         # Save checkpoint every epoch
        load_best_model_at_end=True,   # Required for best validation results
        
        predict_with_generate=True,
        fp16=True,                     # Uses RTX 3090 Tensor Cores
        report_to="none"               # Prevents auto-uploading to clouds
    )