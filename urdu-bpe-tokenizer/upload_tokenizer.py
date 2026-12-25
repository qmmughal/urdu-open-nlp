"""Upload 48K Urdu BPE Tokenizer to Hugging Face Hub."""
from __future__ import annotations
import os
from pathlib import Path
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent

def upload(repo_id: str = "qmmughal/urdu-bpe-tokenizer") -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT_DIR),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["__pycache__", "*.pyc", ".git", ".git/*"],
        commit_message="Initial release: 48K Urdu Byte-Level BPE Tokenizer trained on 61.8M Urdu words (1.221 tok/word)",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Published tokenizer: {url}")
    return url

if __name__ == "__main__":
    upload()
