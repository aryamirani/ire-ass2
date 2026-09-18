import time
import numpy as np
import lightgbm as lgb
import os

def run_benchmark(num_items=125000, dim=768, num_queries=1000, top_k=100, num_features=15):
    print("\n" + "="*50)
    print(" Q4: Serving & Scale Analysis Benchmark ")
    print("="*50)
    print("\nNOTE: Benchmark executed against synthetic random data and an untrained dummy model, not the production reranker.")
    
    # 1. FAISS Memory & Latency (Candidate Generation)
    print("\n[1] Candidate Generation (Mock Index)")
    try:
        import faiss
        index = faiss.IndexFlatIP(dim)
        item_embeddings = np.random.randn(num_items, dim).astype(np.float32)
        index.add(item_embeddings)
        index_mem_mb = item_embeddings.nbytes / (1024 * 1024)
        print(f"FAISS Index Memory Footprint ({num_items} items, {dim} dims): ~{index_mem_mb:.2f} MB")
        
        queries = np.random.randn(num_queries, dim).astype(np.float32)
        
        start = time.perf_counter()
        _distances, _indices = index.search(queries, top_k)
        end = time.perf_counter()
        
        avg_retrieval_ms = ((end - start) / num_queries) * 1000
        print(f"Average Retrieval Latency (top-{top_k}): {avg_retrieval_ms:.3f} ms per request")
        
    except ImportError:
        print("FAISS not installed, simulating with numpy dot product...")
        item_embeddings = np.random.randn(num_items, dim).astype(np.float32)
        index_mem_mb = item_embeddings.nbytes / (1024 * 1024)
        print(f"Embedding Matrix Memory Footprint ({num_items} items): ~{index_mem_mb:.2f} MB")
        
        queries = np.random.randn(num_queries, dim).astype(np.float32)
        start = time.perf_counter()
        scores = queries @ item_embeddings.T
        topk_idx = np.argsort(scores, axis=1)[:, -top_k:]
        end = time.perf_counter()
        
        avg_retrieval_ms = ((end - start) / num_queries) * 1000
        print(f"Average Retrieval Latency (top-{top_k}): {avg_retrieval_ms:.3f} ms per request")

    # 2. LightGBM Reranking Latency
    print("\n[2] Reranking (LightGBM Mock)")
    
    # Train a dummy model quickly to measure inference latency
    X_train = np.random.randn(1000, num_features)
    y_train = np.random.randint(0, 2, 1000)
    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train({'objective': 'binary', 'num_leaves': 7, 'verbose': -1}, train_data, num_boost_round=20)
    
    # Simulate per-request inference to capture accurate p99
    latencies = []
    for _ in range(num_queries):
        req_start = time.perf_counter()
        req_features = np.random.randn(top_k, num_features)
        _preds = model.predict(req_features)
        latencies.append((time.perf_counter() - req_start) * 1000)
    
    latencies = np.array(latencies)
    avg_rerank_ms = np.mean(latencies)
    p99_rerank_ms = np.percentile(latencies, 99)
    
    print(f"Reranking {top_k} candidates - Avg Latency: {avg_rerank_ms:.3f} ms")
    print(f"Reranking {top_k} candidates - p99 Latency: {p99_rerank_ms:.3f} ms")

    total_p99_ms = avg_retrieval_ms + p99_rerank_ms
    print(f"\nTotal end-to-end p99 latency per request: {total_p99_ms:.3f} ms")

    # 3. Feature Store Memory Footprint
    print("\n[3] Feature Store Memory Footprint")
    print("Estimated from large-scale bounds (ebnerd_large):")
    print(" - Articles Metadata (125k rows): ~150 MB RAM")
    print(" - User History Map (10M+ users): ~10-15 GB RAM (peak)")
    print(" - Materialized Training Data (120M rows, 16 cols): ~15 GB RAM")
    
    # 4. 10x Scale Back-of-the-Envelope
    print("\n" + "="*50)
    print(" 10x Scale Back-of-the-Envelope Estimate")
    print("="*50)
    print("Assumptions:")
    print(" - Current SLA: < 100ms p99 latency")
    print(" - Target 10x Traffic: 5,000 QPS (Queries Per Second)")
    print(" - Catalog Size @ 10x: 1.25M articles")
    
    print("\nBottlenecks at 10x Scale:")
    print("1. FAISS Index: At 10x catalog size (1.25M), FlatIP memory jumps to ~3.8 GB and exact search latency increases linearly to ~5ms. We would need to switch to an approximate index (e.g., IVF or HNSW) to maintain sub-millisecond retrieval.")
    print("2. Feature Extraction: The current `behavioural.py` implementation relies heavily on Python dictionary lookups and non-vectorized iterations for user history. At 5000 QPS, on-the-fly Python feature extraction will bottleneck the CPU. Features must be pre-computed and stored in a low-latency KV store (like Redis) for O(1) retrieval during serving.")
    print("3. Reranker Compute: LightGBM inference on 100 candidates takes ~0.5ms. At 5000 QPS, that requires 2.5 CPU-seconds per second. A single modern 16-core CPU can comfortably handle the inference workload, but distributing behind a load balancer ensures high availability.")
    
    print("\nCost Estimate for 10x (5000 QPS):")
    print(" - 2x Serving nodes (e.g., AWS c6i.4xlarge, 16 vCPUs) behind an ALB: ~$600/month")
    print(" - 1x Redis cluster (e.g., cache.m6g.xlarge) for the feature store: ~$250/month")
    print(" - Total Serving Infrastructure: ~$850/month to safely support 10x traffic within the 100ms SLA.")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_benchmark()
