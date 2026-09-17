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

def adapt_ebnerd():
    src_dir = Path("C:/Users/Lenovo/Documents/IRE/IRE A1 EB-NERD/feature_store")
    dst_dir = Path("data/processed/ebnerd")
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    print("Adapting EB-NeRD articles...")
    if (src_dir / "articles.parquet").exists():
        articles_df = pl.read_parquet(src_dir / "articles.parquet")
        articles_df.write_parquet(dst_dir / "articles.parquet")
    else:
        print("EB-NeRD articles.parquet not found!")
        
    print("Adapting EB-NeRD interactions...")
    splits = [("behaviors_train.parquet", "train_interactions.parquet"), 
              ("behaviors_val.parquet", "val_interactions.parquet"),
              ("behaviors_test.parquet", "test_interactions.parquet")]
    
    for src_name, dst_name in splits:
        if (src_dir / src_name).exists():
            df = pl.read_parquet(src_dir / src_name)
            df = df.select(["impression_id", "user_id", "impression_time", "article_ids_inview", "article_ids_clicked", "session_id"])
            df.write_parquet(dst_dir / dst_name)
        else:
            print(f"EB-NeRD {src_name} not found!")
            
    print("Adapting EB-NeRD history...")
    if (src_dir / "history_all.parquet").exists():
        df = pl.read_parquet(src_dir / "history_all.parquet")
        df.write_parquet(dst_dir / "user_history.parquet")
    else:
        print("EB-NeRD history_all.parquet not found!")

if __name__ == "__main__":
    adapt_mind()
    adapt_ebnerd()
    print("\nSchema adaptation complete! The data is now in data/processed/ and ready for build_features.py")
