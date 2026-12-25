"""Upload Urdu Open Literature & Humanities Corpus to Hugging Face Hub in one atomic commit."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parents[1]


def upload(repo_id: str, private: bool = False) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    username = api.whoami()["name"]
    if "/" not in repo_id:
        repo_id = f"{username}/{repo_id}"

    print(f"Authenticated as: {username}")
    print(f"Creating/ensuring dataset repo: {repo_id} (private={private})")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copytree(ROOT_DIR / "data" / "processed", stage / "data")
        for fname in ["README.md", "LICENSE", "stats.json", "requirements.txt"]:
            fpath = ROOT_DIR / fname
            if fpath.exists():
                shutil.copy2(fpath, stage / fname)
        for folder in ["scripts", "tests"]:
            fpath = ROOT_DIR / folder
            if fpath.exists():
                shutil.copytree(
                    fpath,
                    stage / folder,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )

        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=(
                "Initial release: Urdu Open Literature & Humanities Corpus "
                "(Wikisource + Wikiquote + Wikibooks, 6 Parquet configs)"
            ),
        )

    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"\nPublished successfully: {url}")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="urdu-open-literature")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    upload(args.repo_id, private=args.private)
