# run_cli.py
import os
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, losses
from torch.utils.data import DataLoader
from utils import load_dataset, build_training_pairs, build_faiss_index
import faiss
#os-handles file pths and directories.
#pandas -reads the trusted dataset CSV file
#torch-used by Pytorch for tensor operations
#SentenceTransformer-loads the LaBSE model and fine-tunes it.
#DataLoader-batches training data for efficient fine-tuning.
#utils-loads dataset, builds training pairs, and creates FAISS index. helper funtions through utils.py
#faiss-Facebook’s library for fast vector similarity search.

MODEL_DIR = "model/labse_finetuned"
BASE_MODEL = "sentence-transformers/LaBSE"
FINE_TUNE = True
#MODEL_DIR – where to save the fine-tuned model.
#BASE_MODEL – pre-trained multilingual model (LaBSE).
#FINE_TUNE – flag to decide if fine-tuning should happen.


#define fine-tuning function-takes the model,training pairs and training parameters
def fine_tune(model, train_pairs, epochs=2, batch_size=4):
    if len(train_pairs) == 0:
        print("No training pairs available; skipping fine-tuning.")
        return model
    train_dataloader = DataLoader(train_pairs, shuffle=True, batch_size=batch_size)
    #Loads data in batches (small groups) to train efficiently.
    train_loss = losses.CosineSimilarityLoss(model)
    #Loss function — teaches model to make semantically similar sentences (like English & Tamil translations) closer in vector space.
    model.fit(train_objectives=[(train_dataloader, train_loss)], epochs=epochs, show_progress_bar=True)
    #Trains (fine-tunes) the model for the given number of epochs (complete passes through dataset).
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_DIR)
    print(f"Fine-tuned model saved to {MODEL_DIR}")
    return model
    #Creates model folder (if not exist), saves the fine-tuned model, and returns it.

def main():
    print("Loading trusted dataset...")
    df = load_dataset("trusted_sources.csv")
    print(f"Loaded {len(df)} rows.")
    train_pairs = build_training_pairs(df)
    print(f"Built {len(train_pairs)} training pairs.")
    #📘 Main function start — loads your trusted dataset (trusted_sources.csv) and prints how many claims were found.
    # load or train model
    #Builds positive sentence pairs (same id across languages) → used to teach the model how to align multilingual claims
    if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
        print("Loading existing fine-tuned model...")
        model = SentenceTransformer(MODEL_DIR)
    #If a fine-tuned model already exists → just load it (to save time).
    else:
        print(f"Loading base model {BASE_MODEL} ...")
        model = SentenceTransformer(BASE_MODEL)
        if FINE_TUNE:
            model = fine_tune(model, train_pairs, epochs=2, batch_size=4)
    #Otherwise:
            #Load the base LaBSE model
            #Fine-tune it on your dataset (if enabled)
    # build FAISS
    index, embeddings = build_faiss_index(model, df["claim"].tolist())
    print("FAISS index ready. Start querying.")
    #Encodes all trusted claims and builds a FAISS index for fast semantic search.
    # interactive loop

    #Starts a CLI loop — user can type a claim (in English/Tamil/Sinhala).
    #Typing “exit” stops the program
    while True:
        claim = input("\nEnter your claim (or 'exit' to quit): ").strip()
        if claim.lower() in ("exit", "quit"):
            break
        #Converts your input claim into an embedding → searches top 3 most similar claims in the FAISS index.
        #D = distances (smaller = more similar), I = indices of matched claims.
        q_emb = model.encode([claim], convert_to_tensor=False)
        D, I = index.search(torch.tensor(q_emb).cpu().numpy(), 3)
        #🧾 Prints the top matching trusted claims with:
      #Language
      #Claim text
      #Source
      #Similarity score
      #URL to the fact-checked article.
        print("\nTop matches:")
        for dist, idx in zip(D[0], I[0]):
            row = df.iloc[int(idx)]
            similarity = float(1 - (dist / 2))  # approximate mapping for L2
            print(f"• [{row['language']}] {row['claim']}")
            print(f"    Source: {row['source']} | Sim: {similarity:.4f} | URL: {row.get('url','')}")
    print("Goodbye.")

if __name__ == "__main__":
    main()

#summary of this model
#✅ Loads trusted fact-checked dataset
#✅ Builds multilingual training pairs
#✅ Loads or fine-tunes LaBSE
#✅ Creates FAISS similarity index
#✅ Lets you type a news claim and see top 3 semantically similar fact-checked claims — all through terminal