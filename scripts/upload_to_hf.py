#!/usr/bin/env python3
"""Upload checkpoint-3750 to the Hugging Face Hub as a shareable model.

Usage:
    python scripts/upload_to_hf.py --username YOUR_USERNAME [--repo-name roberta-base-sst2-sentiment]

The script pushes the intact model + tokenizer from ./checkpoint-3750 so anyone can
    AutoModelForSequenceClassification.from_pretrained(<repo_id>)

You must be logged in with a WRITE token:
    huggingface-cli login
or uncomment the notebook_login() alternative below.
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "checkpoint-3750"


def main() -> None:
    parser = argparse.ArgumentParser(description="Push checkpoint-3750 to the HF Hub")
    parser.add_argument("--username", required=True, help="Your Hugging Face username")
    parser.add_argument("--repo-name", default="roberta-base-sst2-sentiment")
    parser.add_argument("--private", action="store_true", help="Create a private repo first")
    args = parser.parse_args()

    repo_id = f"{args.username}/{args.repo_name}"
    api = HfApi()

    if args.private:
        # Create an empty PRIVATE repo, then upload into it.
        api.create_repo(repo_id, private=True, exist_ok=True)

    # Upload every file so the model works with from_pretrained() straight away.
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(CKPT_DIR),
        ignore_patterns=["*.md"],
    )
    # Upload the model card (README) last — it doubles as the test upload and UI card.
    api.upload_file(
        repo_id=repo_id,
        path_or_fileobj=str(CKPT_DIR / "README.md"),
        path_in_repo="README.md",
    )

    print(f"\n✅ Live at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
