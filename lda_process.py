"""
LDA topic extraction for URL snapshot data.
Processes all parquet files, extracts topics from full_text using LDA.
Outputs timing info for single-process performance measurement.
"""

import pandas as pd
import numpy as np
import glob
import time
import pickle
import os
from gensim import corpora
from gensim.models import LdaMulticore, LdaModel
from gensim.parsing.preprocessing import preprocess_string, STOPWORDS
import re

# Config
DATA_DIR = "T:/cc_data/url_snapshots"
OUTPUT_DIR = "T:/cc_data/LDA_analysis/intermediate"
NUM_TOPICS = 10
WORKERS = 1  # single-process mode for timing test

# Custom filters: remove very short tokens, numbers
def custom_filter(token):
    if token in STOPWORDS or len(token) < 3 or token.isdigit():
        return None
    return token

def preprocess_text(text):
    """Simple tokenization for speed."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return []
    # lowercase, keep only letters
    text = text.lower()
    tokens = re.findall(r'[a-z]+', text)
    tokens = [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]
    return tokens

def load_all_parquets():
    """Load all parquet files, return list of (file_path, dataframe)."""
    files = glob.glob(f"{DATA_DIR}/**/*.parquet", recursive=True)
    dfs = []
    for f in sorted(files):
        df = pd.read_parquet(f)
        dfs.append((f, df))
    return dfs

def process_single_file(file_path, lda_model, dictionary):
    """Process a single parquet file, return topics for each row."""
    df = pd.read_parquet(file_path)
    results = []
    for text in df['full_text']:
        tokens = preprocess_text(text)
        if len(tokens) < 5:
            results.append(None)
            continue
        bow = dictionary.doc2bow(tokens)
        topic_dist = lda_model.get_document_topics(bow, minimum_probability=0)
        if topic_dist:
            top_topic = max(topic_dist, key=lambda x: x[1])
            results.append(top_topic[0])
        else:
            results.append(None)
    return results

def main():
    print(f"=== LDA Single-Process Timing Test ===")
    print(f"Data dir: {DATA_DIR}")
    print(f"Num topics: {NUM_TOPICS}")
    print(f"Workers: {WORKERS}")
    print()

    # Step 1: collect all texts
    t0 = time.time()
    dfs = load_all_parquets()
    all_texts = []
    file_info = []  # (file_idx, row_idx)
    for fi, (fp, df) in enumerate(dfs):
        for ri, text in enumerate(df['full_text']):
            all_texts.append(text)
            file_info.append((fi, ri))

    load_time = time.time() - t0
    print(f"Step 1 - Loaded {len(all_texts)} documents in {load_time:.1f}s")

    # Step 2: preprocess all texts
    t1 = time.time()
    tokenized = []
    for i, text in enumerate(all_texts):
        tokens = preprocess_text(text)
        tokenized.append(tokens)
        if (i + 1) % 5000 == 0:
            print(f"  Preprocessed {i+1}/{len(all_texts)}")

    preprocess_time = time.time() - t1
    print(f"Step 2 - Preprocessed {len(tokenized)} documents in {preprocess_time:.1f}s")

    # Step 3: build dictionary and corpus
    t2 = time.time()
    dictionary = corpora.Dictionary(tokenized)
    # Filter extremes to reduce vocabulary size
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(tokens) for tokens in tokenized]

    dict_time = time.time() - t2
    print(f"Step 3 - Built dictionary ({len(dictionary)} words) and corpus in {dict_time:.1f}s")

    # Step 4: train LDA model
    t3 = time.time()
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=NUM_TOPICS,
        random_state=42,
        passes=1,  # single pass for speed
        alpha='auto',
        eta='auto'
    )
    train_time = time.time() - t3
    print(f"Step 4 - Trained LDA model in {train_time:.1f}s")

    # Step 5: get document topics
    t4 = time.time()
    doc_topics = []
    for i, bow in enumerate(corpus):
        topic_dist = lda_model.get_document_topics(bow, minimum_probability=0)
        if topic_dist:
            top_topic = max(topic_dist, key=lambda x: x[1])
            doc_topics.append(top_topic[0])
        else:
            doc_topics.append(None)
        if (i + 1) % 5000 == 0:
            print(f"  Assigned topics to {i+1}/{len(corpus)} docs")

    inference_time = time.time() - t4
    print(f"Step 5 - Topic inference in {inference_time:.1f}s")

    # Summary
    total_time = load_time + preprocess_time + dict_time + train_time + inference_time
    print()
    print(f"=== TIMING SUMMARY (single-process) ===")
    print(f"  Data loading:    {load_time:.1f}s")
    print(f"  Preprocessing:   {preprocess_time:.1f}s")
    print(f"  Dict+Corpus:    {dict_time:.1f}s")
    print(f"  LDA training:   {train_time:.1f}s")
    print(f"  Topic inference:{inference_time:.1f}s")
    print(f"  -------------------------")
    print(f"  TOTAL:          {total_time:.1f}s")
    print(f"  Documents:      {len(all_texts)}")
    print(f"  Speed:          {len(all_texts)/total_time:.1f} docs/sec")

    # Save results
    results_df = pd.DataFrame({
        'doc_idx': range(len(all_texts)),
        'top_topic': doc_topics
    })
    results_df.to_parquet(f"{OUTPUT_DIR}/doc_topics.parquet")
    print(f"\nResults saved to {OUTPUT_DIR}/doc_topics.parquet")

    # Save model
    lda_model.save(f"{OUTPUT_DIR}/lda_model.gensim")
    dictionary.save(f"{OUTPUT_DIR}/dictionary.gensim")
    print(f"Model saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
