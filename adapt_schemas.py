import polars as pl
from pathlib import Path

def adapt_mind():
    src_dir = Path("C:/Users/Lenovo/Documents/IRE/IRE A1 MIND/feature_store")
    dst_dir = Path("data/processed/mind")
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    print("Adapting MIND articles...")
    if (src_dir / "news.parquet").exists():
        news_df = pl.read_parquet(src_dir / "news.parquet")
        # Rename to match expected A2 schema
        news_df = news_df.rename({"news_id": "article_id"})
        news_df.write_parquet(dst_dir / "articles.parquet")
    else:
        print("MIND news.parquet not found!")
        
    print("Adapting MIND interactions...")
    splits = [("behaviors_train.parquet", "train_interactions.parquet"), 
              ("behaviors_dev.parquet", "val_interactions.parquet"),
              ("behaviors_val.parquet", "test_interactions.parquet")]
    
    for src_name, dst_name in splits:
        if (src_dir / src_name).exists():
            df = pl.read_parquet(src_dir / src_name)
            df.write_parquet(dst_dir / dst_name)
        else:
            print(f"MIND {src_name} not found!")

if __name__ == '__main__':
    adapt_mind()
    print('\nSchema adaptation complete!')
