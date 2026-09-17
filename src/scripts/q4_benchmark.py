import time
import numpy as np
import lightgbm as lgb
import os

def run_benchmark(num_items=125000, dim=768, num_queries=1000, top_k=100, num_features=15):
    print("\n" + "="*50)
    print(" Q4: Serving & Scale Analysis Benchmark ")
    print("="*50)
    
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


if __name__ == '__main__':
    run_benchmark()
