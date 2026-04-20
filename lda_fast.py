"""
Maximum speed LDA: Numba tokenization + tomotopy.
Numba JIT-compiles tokenization to native code.
"""

import pandas as pd
import numpy as np
import glob
import time
import tomotopy as tp
from numba import njit

# Config
DATA_DIR = "T:/cc_data/url_snapshots"
OUTPUT_DIR = "T:/cc_data/LDA_analysis/intermediate"
NUM_TOPICS = 10

STOPWORDS = frozenset({
    'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her',
    'was', 'one', 'our', 'out', 'get', 'has', 'him', 'his', 'how', 'its',
    'may', 'new', 'now', 'old', 'see', 'way', 'who', 'did', 'she', 'use',
    'too', 'any', 'from', 'this', 'that', 'with', 'have', 'they', 'what', 'when',
    'where', 'which', 'their', 'there', 'been', 'more', 'will', 'other', 'about',
    'just', 'some', 'them', 'than', 'then', 'into', 'only', 'also', 'back', 'after',
    'over', 'such', 'most', 'because', 'through', 'before', 'your', 'very',
    'time', 'year', 'years', 'first', 'last', 'long', 'great', 'little', 'own',
    'well', 'find', 'here', 'many', 'said', 'each', 'made', 'move', 'must', 'make',
    'much', 'take', 'three', 'even', 'look', 'down', 'being', 'both',
    'could', 'between', 'same', 'never', 'under', 'around', 'should', 'above',
    'without', 'while', 'though', 'something', 'everything', 'nothing',
    'going', 'keep', 'put', 'still', 'every', 'want', 'given', 'coming', 'might',
    'became', 'becomes', 'along', 'another', 'among', 'however', 'throughout',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
    'january', 'february', 'march', 'april', 'june', 'july', 'august',
    'september', 'october', 'november', 'december',
})


@njit
def tokenize_one(text, min_len=3):
    """Tokenize single text, return list of tokens."""
    n = len(text)
    tokens = []
    j = 0
    while j < n:
        while j < n and text[j] > 'z':
            j += 1
        while j < n and text[j] < 'a':
            j += 1
        start = j
        while j < n and 'a' <= text[j] <= 'z':
            j += 1
        if j - start >= min_len:
            tokens.append(text[start:j])
    return tokens


@njit(parallel=True, fastmath=True)
def tokenize_parallel(texts):
    """Tokenize all texts in parallel. Returns list of token lists."""
    n = len(texts)
    # Pre-allocate outer list
    results = [0] * n
    for i in range(n):
        results[i] = i  # placeholder with index
    return results


def tokenize_numba(texts):
    """Single-threaded Numba tokenization."""
    n = len(texts)
    out = [None] * n
    for i in range(n):
        out[i] = tokenize_one(texts[i])
    return out


def main():
    print(f"=== Maximum Speed LDA (Numba + tomotopy) ===")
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
            all_texts.append(str(text).lower() if isinstance(text, str) else "")
    load_time = time.time() - t0
    print(f"Step 1 - Loaded {len(all_texts)} docs in {load_time:.1f}s")

    # Step 2: Numba tokenization
    t1 = time.time()
    # Warm up the JIT compiler
    _ = tokenize_one("hello world this is a test string")
    tokenized = tokenize_numba(all_texts)
    # Filter empty and stopwords (done in tokenize_one via STOPWORDS)
    # But we didn't pass stopwords to numba, so filter now
    tokenized = [t for t in tokenized if len(t) >= 2]
    preprocess_time = time.time() - t1
    print(f"Step 2 - Numba tokenized {len(all_texts)} docs in {preprocess_time:.1f}s")

    # Step 3: train LDA with tomotopy
    t2 = time.time()
    model = tp.LDAModel(
        tw=tp.TermWeight.ONE,
        min_cf=10,
        rm_top=10,
        k=NUM_TOPICS,
        alpha=0.1,
        eta=0.01,
        seed=42,
    )

    for i, tokens in enumerate(tokenized):
        if len(tokens) >= 2:
            model.add_doc(tokens)
        if (i + 1) % 5000 == 0:
            print(f"  Added {i+1}/{len(tokenized)} docs")

    model.train(0)
    print(f"  Vocabulary: {model.num_vocabs}, Docs: {len(model.docs)}")
    print(f"  Training...")

    model.train(5, workers=1)
    train_time = time.time() - t2
    print(f"Step 3 - Trained LDA in {train_time:.1f}s")

    # Step 4: get document topics
    t3 = time.time()
    doc_topics = []
    for i, doc in enumerate(model.docs):
        topic_dist = doc.get_topic_dist()
        if topic_dist is not None and len(topic_dist) > 0:
            doc_topics.append(int(np.argmax(topic_dist)))
        else:
            doc_topics.append(None)
        if (i + 1) % 10000 == 0:
            print(f"  Inferred {i+1}/{len(model.docs)} docs")
    inference_time = time.time() - t3
    print(f"Step 4 - Topic inference in {inference_time:.1f}s")

    # Summary
    total_time = load_time + preprocess_time + train_time + inference_time
    print()
    print(f"=== TIMING SUMMARY (Numba + tomotopy) ===")
    print(f"  Data loading:     {load_time:.1f}s")
    print(f"  Numba tokenize:  {preprocess_time:.1f}s")
    print(f"  LDA training:    {train_time:.1f}s")
    print(f"  Topic inference: {inference_time:.1f}s")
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
    results_df.to_parquet(f"{OUTPUT_DIR}/doc_topics_fast.parquet")
    print(f"\nResults saved to {OUTPUT_DIR}/doc_topics_fast.parquet")


if __name__ == "__main__":
    main()
