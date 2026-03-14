import os
import zipfile
from pathlib import Path

def create_share_zip(output_filename="RAG_Project_Share.zip"):
    # Root directory of the project
    root_dir = Path(__file__).resolve().parent
    
    # Folders/Files to EXCLUDE from the ZIP
    exclude_items = {
        "models",          # 10 GB
        "rag_env",         # Virtual Environment
        "__pycache__",     # Python Cache
        "logs",            # Local Logs
        "cache",           # Local Cache
        ".git",            # Git history
        "vectordb",        # Search indices (recreated on ingest)
        output_filename    # Don't zip the zip itself
    }

    print(f"Creating lightweight shareable zip: {output_filename}")
    
    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Walk through the directory tree
        for folder_root, dirs, files in os.walk(root_dir):
            # Convert to Path object for easier handling
            rel_path = Path(folder_root).relative_to(root_dir)
            
            # Check if any part of the path is in the exclude list
            if any(part in exclude_items for part in rel_path.parts):
                continue
            
            # Filter the directories in-place to prevent os.walk from entering excluded folders
            dirs[:] = [d for d in dirs if d not in exclude_items]
            
            for file in files:
                if file in exclude_items:
                    continue
                
                file_path = Path(folder_root) / file
                archive_name = rel_path / file
                
                print(f"  + Adding: {archive_name}")
                zipf.write(file_path, archive_name)

    print(f"\nDone! You can now send '{output_filename}' to your friend.")
    print(f"Location: {root_dir / output_filename}")

if __name__ == "__main__":
    create_share_zip()
