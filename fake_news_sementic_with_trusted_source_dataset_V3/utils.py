# utils.py
import os
import pandas as pd
from sentence_transformers import InputExample
import torch
import faiss

#os → to check file paths and manage files.
#pandas → to load and handle the dataset (trusted_sources.csv).
#InputExample (from Sentence Transformers) → used to create sentence pairs for fine-tuning.
#torch → needed for tensor operations.
#faiss → Facebook’s library for fast vector similarity search.

#if not os.path.exists(path):
#raise FileNotFoundError(f"{path} not found. Run scraper.py first.")

def load_dataset(path="trusted_sources.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run scraper.py first.")
    df = pd.read_csv(path)
    #Reads the CSV file into a Pandas DataFrame.
    for c in ["id", "source", "claim", "language"]:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' missing in CSV")
    return df
#✅ Makes sure the dataset contains all required columns.
#If any are missing (like “claim” or “language”), it raises an error.

#Creates cross-language positive training pairs for fine-tuning.
def build_training_pairs(df):
    pairs = []
    grouped = df.groupby("id")
    for gid, g in grouped:
        texts = g["claim"].tolist()
        if len(texts) < 2:
            continue
        for i in range(len(texts)):
            for j in range(i+1, len(texts)):
                pairs.append(InputExample(texts=[texts[i], texts[j]], label=1.0))
    return pairs

#Builds a FAISS index from the claim texts using the provided model.
def build_faiss_index(model, texts, use_l2=True):
    embeddings = model.encode(texts, convert_to_tensor=False, show_progress_bar=True)
    dim = embeddings[0].shape[0]
    if use_l2:
        index = faiss.IndexFlatL2(dim)
    else:
        index = faiss.IndexFlatIP(dim)  # inner product
    index.add(torch.tensor(embeddings).cpu().numpy())
    return index, embeddings
