import numpy as np
from datasets import load_dataset
from transformers import(
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    pipeline
)
from sklearn.metrics import  accuracy_score,precision_recall_fscore_support
import evaluate
import os
os.environ["WANDB_MODE"] = "disabled"


#CONFIG
MODEL_NAME = "distilbert-base-uncased"
ZERO_SHOT_MODEL="facebook/bart-large-mnli"
TASK="tweet_eval"
SUBSET="sentiment"
OUTPUT_DIR="./distilbert-sentiment"
BATCH_SIZE=16
EPOCHS=3
MAX_LEN=128

CANDIDATE_LABELS=["positive","neutral","negative"]

#-----------------------------------------------------------------------
def compute_metrics(pred):
    labels=pred.label_ids
    preds=np.argmax(pred.predictions,axis=1)
    precision,recall,f1,_=precision_recall_fscore_support(labels,preds,average="weighted")
    acc=accuracy_score(labels,preds)
    return {
        'accuracy':acc,
        'precision':precision,
        'recall':recall,
        'f1':f1
    }





print("Loading Dataset......")
ds=load_dataset(TASK,SUBSET)
print(ds)

train_ds=ds["train"]
test_ds=ds["test"]
val_ds=ds["validation"]

print("Loading tokenizer and model......")
tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,use_fast=True)
model=AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,num_labels=3)

def preprocess(examples):
    return tokenizer(examples['text'],truncation=True,padding='max_length',max_length=MAX_LEN)

print("Tokenizing......")
train_tok=train_ds.map(preprocess,batched=True)
val_tok=val_ds.map(preprocess,batched=True)
test_tok=test_ds.map(preprocess,batched=True)

cols_to_return=["input_ids","attention_mask","label"]
train_tok.set_format(type="torch",columns=cols_to_return)
test_tok.set_format(type="torch",columns=cols_to_return)
val_tok.set_format(type="torch",columns=cols_to_return)


training_args=TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    logging_strategy='epoch',
    save_total_limit=2,
    push_to_hub=False,
    report_to="none",
    resume_from_checkpoint=True
)

trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    compute_metrics=compute_metrics
)

print("Starting Training......  ")
trainer.train()

print("Evaluating fine-tuned model on test set .....")
ft_metrics=trainer.evaluate(test_tok)
print(f"Fine-tuned metrics : {ft_metrics}")

print("Saving model to",OUTPUT_DIR)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Running zero-shot baseline with",ZERO_SHOT_MODEL)
zsp=pipeline("zero-shot-classification",model=ZERO_SHOT_MODEL,device=0)

y_true=[]
y_pred=[]
label_map={0:"negative",1:"neutral",2:"positive"}


try:
    print("Label names from dataset:",ds["train"].features["label"].names)
except Exception as e:
    print("exception : ",e)

BATCH=64
for i in range(0,len(test_ds),BATCH):
    batch=test_ds[i:i+BATCH]
    texts=batch["text"]

    outputs=zsp(texts,candidate_labels=CANDIDATE_LABELS)
    for out,l in zip(outputs,batch["label"]):

        pred_label=out["labels"][0]

        if pred_label=="positve":
            pred_idx=2
        elif pred_label=="neutral":
            pred_idx=1
        else:
            pred_idx=0

        y_pred.append(pred_idx)
        y_true.append(l)

# compute metrics for zero-shot
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
acc = accuracy_score(y_true, y_pred)
zs_metrics = {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}
print("Zero-shot metrics:", zs_metrics)

# 8) Print comparison
print("\n=== Comparison ===")
print("Fine-tuned (test):", {k: v for k, v in ft_metrics.items() if k in ['eval_accuracy','eval_f1','eval_precision','eval_recall'] or k.startswith('eval_')})
print("Zero-shot:", zs_metrics)
