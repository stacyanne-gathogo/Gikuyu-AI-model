import os
import pandas as pd
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def prepare_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    cleaned_path = os.path.join(DATA_DIR, "thiomi_cleaned.csv")

    if os.path.exists(cleaned_path):
        print(f"Loading existing dataset from {cleaned_path}...")
        df = pd.read_csv(cleaned_path)
    else:
        print("Downloading dataset from Hugging Face...")
        dataset = load_dataset("NjeriKahoro/thiomi-multilingual-text")
        df = pd.DataFrame(dataset["train"])
        df.dropna(inplace=True)
        df.to_csv(cleaned_path, index=False)

    train_df = df.sample(frac=0.8, random_state=42)
    test_df = df.drop(train_df.index)

    train_df.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
    test_df.to_csv(os.path.join(DATA_DIR, "test.csv"), index=False)
    print(f"Data ready in {DATA_DIR}: {len(train_df)} train, {len(test_df)} test.")

if __name__ == "__main__":
    prepare_data()