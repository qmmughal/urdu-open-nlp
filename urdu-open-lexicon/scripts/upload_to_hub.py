"""Upload the Urdu Open Lexicon dataset (Parquet + README + LICENSE) to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parents[1]


def upload(repo_id: str, private: bool = False) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")

    api = HfApi(token=token)
    user = api.whoami()
    username = user["name"]
    if "/" not in repo_id:
        repo_id = f"{username}/{repo_id}"

    print(f"Authenticated as: {username}")
    print(f"Creating/ensuring dataset repo: {repo_id} (private={private})")
    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    print("Staging release files for a single clean Hugging Face Hub commit ...")
    import shutil
    import tempfile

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
                "Initial release: Urdu Open Lexicon & Multi-Task Linguistic Suite "
                "(190,548 rows across 8 Parquet configs)"
            ),
        )

    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"\nPublished successfully: {url}")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload Urdu Open Lexicon to Hugging Face Hub.")
    parser.add_argument("--repo-id", default="urdu-open-lexicon", help="HF dataset repo name or owner/name")
    parser.add_argument("--private", action="store_true", help="Create as private repo")
    args = parser.parse_args()
    upload(args.repo_id, private=args.private)
