import os
import sys
import argparse
from huggingface_hub import snapshot_download

def download_model(model_id, target_dir):
    print(f"Starting download for {model_id}...")
    
    # Force online mode in THIS process
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    
    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=target_dir,
            local_dir_use_symlinks=False,
            local_files_only=False
        )
        print("Download successful!")
        return 0
    except Exception as e:
        print(f"Download failed: {e}")
        return 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--target_dir", required=True)
    args = parser.parse_args()
    
    sys.exit(download_model(args.model_id, args.target_dir))
