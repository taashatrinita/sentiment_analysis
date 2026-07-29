import os
import argparse
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from datasets import Dataset

def main():
    parser = argparse.ArgumentParser(description="BERT Sentiment Analysis Training")
    parser.add_argument("--dataset-path", type=str, default="dataset/Flipkart_reviews.csv", help="Path to CSV dataset")
    parser.add_argument("--sample-size", type=int, default=None, help="Optionally limit dataset size for fast training run")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for training and evaluation")
    parser.add_argument("--output-dir", type=str, default="model/bert_sentiment_model", help="Directory to save fine-tuned model")
    args = parser.parse_args()

    print(f"=== BERT Sentiment Analysis Pipeline ===")
    print(f"Dataset path: {args.dataset_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"Dataset CSV not found at '{args.dataset_path}'")

    print("\n1. Loading and cleaning data...")
    df = pd.read_csv(args.dataset_path)
    df["Review"] = df["Review"].fillna("")
    df["Summary"] = df["Summary"].fillna("")
    df["text"] = (df["Review"] + " " + df["Summary"]).str.strip()
    df = df[df["text"] != ""].dropna(subset=["Sentiment"])

    print(f"Cleaned dataset total rows: {len(df)}")
    if args.sample_size and args.sample_size < len(df):
        df = df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)
        print(f"Subsampled dataset size for fast execution: {len(df)}")

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["Sentiment"])
    print("Classes found:", label_encoder.classes_)

    print("\n2. Splitting dataset (80/20)...")
    train_df, test_df = train_test_split(
        df[["text", "label"]],
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )
    print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")

    train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

    print("\n3. Tokenizing text with BERT Tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    def tokenize_fn(examples):
        texts = [str(t) for t in examples["text"]]
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=128
        )

    train_dataset = train_dataset.map(tokenize_fn, batched=True)
    test_dataset = test_dataset.map(tokenize_fn, batched=True)

    train_dataset = train_dataset.remove_columns(["text"])
    test_dataset = test_dataset.remove_columns(["text"])

    train_dataset.set_format("torch")
    test_dataset.set_format("torch")

    print("\n4. Initializing BERT model...")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(label_encoder.classes_)
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
        acc = accuracy_score(labels, preds)
        return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=20,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    print("\n5. Training model...")
    trainer.train()

    print("\n6. Evaluating model performance...")
    eval_results = trainer.evaluate()
    print("Eval Results:", eval_results)

    predictions_output = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions_output.predictions, axis=1)
    y_true = predictions_output.label_ids

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

    print("\n7. Testing inference predictions...")
    def predict_sentiment(test_text: str) -> str:
        model.to(device)
        model.eval()
        inputs = tokenizer(test_text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        pred_idx = torch.argmax(outputs.logits, dim=1).item()
        return label_encoder.inverse_transform([pred_idx])[0]

    sample_pos = "Very comfortable value of money and color is exactly same. Size perfect durability and flexible.. look is also very elegant"
    sample_neg = "Very bad brand shoetopia….they failed to maintain the quality of the product….. very hopeless brand"

    print(f"Positive Sample Output: {predict_sentiment(sample_pos)}")
    print(f"Negative Sample Output: {predict_sentiment(sample_neg)}")

    print(f"\n8. Saving model to '{args.output_dir}'...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done! Sentiment Analysis pipeline executed successfully.")

if __name__ == "__main__":
    main()
