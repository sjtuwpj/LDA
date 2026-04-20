"""
LDA Topic Extraction - Optimized Single-Process Version
Uses tomotopy (C++ Gibbs sampling) + fast tokenization.
Fast enough for testing on ~28K documents.
"""

import pandas as pd
import numpy as np
import glob
import time
import tomotopy as tp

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


def main():
    t0 = time.time()

    # Load all parquet files
    files = sorted(glob.glob(f"{DATA_DIR}/**/*.parquet", recursive=True))
    dfs = [pd.read_parquet(f) for f in files]
    all_texts = pd.concat([df['full_text'].astype(str).str.lower() for df in dfs]).tolist()
    load_time = time.time() - t0
    print(f"Loaded {len(all_texts)} docs in {load_time:.1f}s")

    # Tokenize: split() + stopword filter (frozenset for O(1) lookup)
    t1 = time.time()
    tokenized = [
        [w for w in t.split() if len(w) >= 3 and w not in STOPWORDS]
        for t in all_texts
    ]
    tokenized = [t for t in tokenized if len(t) >= 2]
    tokenize_time = time.time() - t1
    print(f"Tokenized {len(all_texts)} docs in {tokenize_time:.1f}s")

    # Train LDA with tomotopy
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
    for tokens in tokenized:
        model.add_doc(tokens)
    model.train(0)
    model.train(5, workers=1)
    train_time = time.time() - t2
    print(f"Trained LDA in {train_time:.1f}s (vocab={model.num_vocabs})")

    # Topic inference
    t3 = time.time()
    doc_topics = [int(np.argmax(doc.get_topic_dist())) for doc in model.docs]
    inference_time = time.time() - t3
    print(f"Topic inference in {inference_time:.1f}s")

    total_time = time.time() - t0
    print()
    print(f"=== TIMING SUMMARY ===")
    print(f"  Data loading:    {load_time:.1f}s")
    print(f"  Tokenization:    {tokenize_time:.1f}s")
    print(f"  LDA training:    {train_time:.1f}s")
    print(f"  Topic inference: {inference_time:.1f}s")
    print(f"  -------------------------")
    print(f"  TOTAL:           {total_time:.1f}s")
    print(f"  Speed:           {len(all_texts)/total_time:.1f} docs/sec")
    print(f"  vs gensim:      {159.5/total_time:.1f}x faster")

    print()
    print("=== TOP WORDS PER TOPIC ===")
    for ti in range(model.k):
        words = model.get_topic_words(ti, top_n=10)
        print(f"  Topic {ti}: {', '.join(w for w, _ in words)}")

    results_df = pd.DataFrame({
        'doc_idx': range(len(doc_topics)),
        'top_topic': doc_topics
    })
    results_df.to_parquet(f"{OUTPUT_DIR}/doc_topics_final.parquet")
    print(f"\nSaved to {OUTPUT_DIR}/doc_topics_final.parquet")


if __name__ == "__main__":
    main()
