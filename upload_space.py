"""Upload the Urdu Open NLP Suite Gradio app to Hugging Face Spaces."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent


def upload(repo_id: str = "qmmughal/urdu-open-suite") -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(ROOT_DIR),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=["upload_space.py", "__pycache__", "*.pyc", ".git", ".git/*"],
        commit_message="Deploy Urdu Open NLP Suite interactive Static Space (+ Gradio app.py)",
    )
    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"Space deployed: {url}")
    return url


if __name__ == "__main__":
    upload()
