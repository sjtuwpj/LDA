"""
Maximum speed LDA: sklearn for vectorization + tomotopy for training.
Sklearn's CountVectorizer runs tokenization in C, much faster than Python regex.
"""

import pandas as pd
import numpy as np
import glob
import time
import tomotopy as tp
from sklearn.feature_extraction.text import CountVectorizer

# Config
DATA_DIR = "T:/cc_data/url_snapshots"
OUTPUT_DIR = "T:/cc_data/LDA_analysis/intermediate"
NUM_TOPICS = 10

def main():
    print(f"=== Maximum Speed LDA ===")
    print(f"Data dir: {DATA_DIR}")
    print(f"Num topics: {NUM_TOPICS}")
    print()

    # Step 1: load all parquet files
    t0 = time.time()
    files = glob.glob(f"{DATA_DIR}/**/*.parquet", recursive=True)
    all_texts = []
    for f in sorted(files):
        df = pd.read_parquet(f)
        for text in df['full_text']:
            all_texts.append(str(text) if isinstance(text, str) and len(text.strip()) > 0 else "")
    load_time = time.time() - t0
    print(f"Step 1 - Loaded {len(all_texts)} docs in {load_time:.1f}s")

    # Step 2: vectorize with sklearn (C-level tokenization + vocab filtering)
    t1 = time.time()
    vectorizer = CountVectorizer(
        max_df=0.3,
        min_df=10,
        max_features=50000,
        stop_words='english',
        token_pattern=r'[a-z]{3,}',  # 3+ char words
        lowercase=True,
    )
    doc_term_matrix = vectorizer.fit_transform(all_texts)
    vocab = vectorizer.get_feature_names_out()
    vocab_size = len(vocab)
    vectorize_time = time.time() - t1
    print(f"Step 2 - Vectorized: {doc_term_matrix.shape[0]} docs x {vocab_size} vocab in {vectorize_time:.1f}s")
    print(f"    Matrix: {doc_term_matrix.shape}, nnz={doc_term_matrix.nnz}")

    # Step 3: build token lists for tomotopy from sparse matrix
    t2 = time.time()
    doc_tokens_list = [None] * doc_term_matrix.shape[0]
    for i in range(doc_term_matrix.shape[0]):
        row = doc_term_matrix.getrow(i)
        indices = row.indices
        data = row.data
        tokens = []
        for j in range(len(indices)):
            tokens.extend([vocab[indices[j]]] * data[j])
        doc_tokens_list[i] = tokens
        if (i + 1) % 5000 == 0:
            print(f"  Built tokens for {i+1}/{doc_term_matrix.shape[0]} docs")

    tokenize_time = time.time() - t2
    print(f"Step 3 - Built token lists in {tokenize_time:.1f}s")

    # Step 4: train LDA with tomotopy
    t3 = time.time()
    model = tp.LDAModel(
        tw=tp.TermWeight.ONE,
        min_cf=5,
        rm_top=5,
        k=NUM_TOPICS,
        alpha=0.1,
        eta=0.01,
        seed=42,
    )

    for tokens in doc_tokens_list:
        if len(tokens) >= 1:
            model.add_doc(tokens)

    model.train(0)
    print(f"  Vocabulary: {model.num_vocabs}, Docs: {len(model.docs)}")
    print(f"  Training...")

    model.train(5, workers=1)
    train_time = time.time() - t3
    print(f"Step 4 - Trained LDA in {train_time:.1f}s")

    # Step 5: get document topics
    t4 = time.time()
    doc_topics = []
    for i, doc in enumerate(model.docs):
        topic_dist = doc.get_topic_dist()
        if topic_dist is not None and len(topic_dist) > 0:
            doc_topics.append(int(np.argmax(topic_dist)))
        else:
            doc_topics.append(None)
        if (i + 1) % 10000 == 0:
            print(f"  Inferred {i+1}/{len(model.docs)} docs")
    inference_time = time.time() - t4
    print(f"Step 5 - Topic inference in {inference_time:.1f}s")

    # Summary
    total_time = load_time + vectorize_time + tokenize_time + train_time + inference_time
    print()
    print(f"=== TIMING SUMMARY ===")
    print(f"  Data loading:     {load_time:.1f}s")
    print(f"  Vectorization:    {vectorize_time:.1f}s")
    print(f"  Tokenize:         {tokenize_time:.1f}s")
    print(f"  LDA training:     {train_time:.1f}s")
    print(f"  Topic inference:  {inference_time:.1f}s")
    print(f"  -------------------------")
    print(f"  TOTAL:            {total_time:.1f}s")
    print(f"  Documents:        {len(all_texts)}")
    print(f"  Speed:            {len(all_texts)/total_time:.1f} docs/sec")

    # Top words per topic
    print()
    print("=== TOP WORDS PER TOPIC ===")
    for topic_idx in range(model.k):
        words = model.get_topic_words(topic_idx, top_n=10)
        print(f"  Topic {topic_idx}: {', '.join(w for w, _ in words)}")

    # Save
    results_df = pd.DataFrame({
        'doc_idx': range(len(doc_topics)),
        'top_topic': doc_topics
    })
    results_df.to_parquet(f"{OUTPUT_DIR}/doc_topics_tomotopy.parquet")
    print(f"\nResults saved to {OUTPUT_DIR}/doc_topics_tomotopy.parquet")

if __name__ == "__main__":
    main()
