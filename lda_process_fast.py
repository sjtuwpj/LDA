"""
Fast LDA using sklearn's online LDA (Hoffman et al. algorithm).
Single-process, optimized for speed.
"""

import pandas as pd
import numpy as np
import glob
import time
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Config
DATA_DIR = "T:/cc_data/url_snapshots"
OUTPUT_DIR = "T:/cc_data/LDA_analysis/intermediate"
NUM_TOPICS = 10

def preprocess_text(text):
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""
    text = text.lower()
    tokens = re.findall(r'[a-z]+', text)
    tokens = [t for t in tokens if len(t) >= 3]
    return " ".join(tokens)

def load_all_parquets():
    files = glob.glob(f"{DATA_DIR}/**/*.parquet", recursive=True)
    dfs = []
    for f in sorted(files):
        df = pd.read_parquet(f)
        dfs.append(df)
    return dfs

def main():
    print(f"=== Fast Online LDA (sklearn) ===")
    print(f"Data dir: {DATA_DIR}")
    print(f"Num topics: {NUM_TOPICS}")
    print()

    # Step 1: load all data
    t0 = time.time()
    dfs = load_all_parquets()
    load_time = time.time() - t0
    print(f"Step 1 - Loaded {len(dfs)} files, {sum(len(d) for d in dfs)} total rows in {load_time:.1f}s")

    # Step 2: preprocess texts
    t1 = time.time()
    all_texts = []
    for df in dfs:
        for text in df['full_text']:
            all_texts.append(preprocess_text(text))

    preprocess_time = time.time() - t1
    print(f"Step 2 - Preprocessed {len(all_texts)} docs in {preprocess_time:.1f}s")

    # Step 3: vectorize with CountVectorizer (tokenization + vocabulary)
    t2 = time.time()
    vectorizer = CountVectorizer(
        max_df=0.5,       # ignore terms appearing in >50% docs
        min_df=5,         # ignore terms appearing in <5 docs
        max_features=30000, # cap vocabulary to 30K
        stop_words='english',
        token_pattern=r'[a-z]{3,}',  # only words >= 3 chars
    )
    doc_term_matrix = vectorizer.fit_transform(all_texts)
    vocab = vectorizer.get_feature_names_out()
    vocab_size = len(vocab)
    n_docs = doc_term_matrix.shape[0]
    vectorize_time = time.time() - t2
    print(f"Step 3 - Vectorized: {n_docs} docs x {vocab_size} vocab in {vectorize_time:.1f}s")
    print(f"    Matrix shape: {doc_term_matrix.shape}, nnz: {doc_term_matrix.nnz}, density: {doc_term_matrix.nnz / (n_docs * vocab_size):.4f}")

    # Step 4: train Online LDA
    t3 = time.time()
    lda = LatentDirichletAllocation(
        n_components=NUM_TOPICS,
        doc_topic_prior=0.1,      # alpha
        topic_word_prior=0.01,    # beta/eta
        learning_method='online', # Hoffman's online VB
        learning_decay=0.7,
        learning_offset=10.0,
        batch_size=4096,          # large batch for speed
        max_iter=10,              # online passes
        random_state=42,
        n_jobs=1,                 # single process as required
        verbose=1,
    )
    lda.fit(doc_term_matrix)
    train_time = time.time() - t3
    print(f"Step 4 - Trained LDA in {train_time:.1f}s")

    # Step 5: get document topics
    t4 = time.time()
    doc_topics = lda.transform(doc_term_matrix)
    inference_time = time.time() - t4
    print(f"Step 5 - Topic inference in {inference_time:.1f}s")

    # Assign dominant topic
    dominant_topic = np.argmax(doc_topics, axis=1)

    # Summary
    total_time = load_time + preprocess_time + vectorize_time + train_time + inference_time
    print()
    print(f"=== TIMING SUMMARY (single-process, Online LDA) ===")
    print(f"  Data loading:      {load_time:.1f}s")
    print(f"  Preprocessing:     {preprocess_time:.1f}s")
    print(f"  Vectorization:     {vectorize_time:.1f}s")
    print(f"  LDA training:      {train_time:.1f}s")
    print(f"  Topic inference:   {inference_time:.1f}s")
    print(f"  -------------------------")
    print(f"  TOTAL:             {total_time:.1f}s")
    print(f"  Documents:         {n_docs}")
    print(f"  Speed:             {n_docs/total_time:.1f} docs/sec")

    # Save results
    results_df = pd.DataFrame({
        'doc_idx': range(n_docs),
        'top_topic': dominant_topic,
        'topic_probs': [doc_topics[i].tolist() for i in range(n_docs)]
    })
    results_df.to_parquet(f"{OUTPUT_DIR}/doc_topics_fast.parquet")
    print(f"\nResults saved to {OUTPUT_DIR}/doc_topics_fast.parquet")

    # Print top words per topic
    print()
    print("=== TOP WORDS PER TOPIC ===")
    for topic_idx, topic in enumerate(lda.components_):
        top_word_indices = topic.argsort()[:-11:-1]
        top_words = [vocab[i] for i in top_word_indices]
        print(f"  Topic {topic_idx}: {', '.join(top_words)}")

if __name__ == "__main__":
    main()
