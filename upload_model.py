"""Upload Classical Urdu Author Attribution model to Hugging Face Hub."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent


def upload(repo_id: str = "qmmughal/urdu-author-attribution") -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT_DIR),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["__pycache__", "*.pyc", ".git", ".git/*", ".pytest_cache"],
        commit_message="Initial release: Classical Urdu Author Attribution (150-class skops model)",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Model published: {url}")
    return url


if __name__ == "__main__":
    upload()
