import os
import json
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

MODEL_CHECKPOINT = "facebook/nllb-200-distilled-600M"
SRC_LANG = "kik_Latn"
TGT_LANG = "eng_Latn"

def train_model():
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    source_col = train_df.columns[0]
    target_col = train_df.columns[1]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)

    def preprocess(examples):
        inputs = [str(x) for x in examples[source_col]]
        targets = [str(x) for x in examples[target_col]]
        return tokenizer(inputs, text_target=targets, max_length=128, truncation=True)

    train_ds = Dataset.from_pandas(train_df).map(preprocess, batched=True)
    test_ds = Dataset.from_pandas(test_df).map(preprocess, batched=True)

    args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(BASE_DIR, "checkpoints"),
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        save_total_limit=1,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
    )

    trainer.train()
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    metrics = trainer.evaluate()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    train_model()