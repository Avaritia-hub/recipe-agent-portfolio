"""Export public recipe documents and optionally index them in a RAGFlow dataset."""

import argparse
import getpass
import mimetypes
import os
import re
from pathlib import Path

import httpx

from app.catalog import RecipeCatalog
from app.models import Recipe

ROOT = Path(__file__).resolve().parents[1]
PARSEABLE = {"0", "UNSTART"}


def recipe_documents(recipes: list[Recipe]) -> dict[str, bytes]:
    documents = {}
    for recipe in recipes:
        ingredients = "、".join(
            f"{item.name} {item.amount:g}{item.unit or ''}" if item.amount is not None else item.name
            for item in recipe.ingredients
        )
        steps = "\n".join(f"{index}. {step}" for index, step in enumerate(recipe.steps, 1))
        lines = [
            f'"recipe_id": "{recipe.id}"',
            f"菜名：{recipe.name}",
            f"标签：{'、'.join(recipe.tags)}",
            f"食材：{ingredients}",
            "烹饪步骤：",
            steps,
        ]
        documents[f"{recipe.id}.txt"] = ("\n".join(lines) + "\n").encode("utf-8")
    return documents


def api(client: httpx.Client, method: str, path: str, **kwargs):
    response = client.request(method, path, **kwargs)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict) or body.get("code") != 0:
        code = body.get("code") if isinstance(body, dict) else None
        raise RuntimeError(f"RAGFlow refused {method} {path} (code={code}). Check the dataset and API key.")
    return body.get("data")


def list_documents(client: httpx.Client, path: str) -> dict[str, dict]:
    entries = {}
    seen_ids = set()
    page = 1
    while True:
        data = api(client, "GET", path, params={"page": page, "page_size": 100})
        docs = data["docs"]
        if not docs:
            return entries
        page_ids = {doc["id"] for doc in docs}
        if seen_ids.intersection(page_ids):
            raise RuntimeError("RAGFlow returned overlapping document pages. Retry after uploads to this dataset finish.")
        seen_ids.update(page_ids)
        entries.update((doc["name"], doc) for doc in docs)
        page += 1


def import_documents(
    client: httpx.Client, dataset_id: str, documents: dict[str, bytes], batch_size: int = 20,
) -> tuple[int, int]:
    dataset_path = f"/api/v1/datasets/{dataset_id}"
    path = f"{dataset_path}/documents"
    existing = list_documents(client, path)
    missing = [name for name in documents if name not in existing]
    queued = [doc["id"] for name, doc in existing.items()
              if name in documents and str(doc.get("run")).upper() in PARSEABLE]
    for offset in range(0, len(missing), batch_size):
        names = missing[offset:offset + batch_size]
        files = [("file", (name, documents[name], mimetypes.guess_type(name)[0] or "text/plain")) for name in names]
        uploaded = api(client, "POST", path, files=files)
        by_name = {doc["name"]: doc["id"] for doc in uploaded}
        if set(names) != set(by_name):
            raise RuntimeError("The response did not confirm every uploaded document. Rerun to resume.")
        queued.extend(by_name.values())
    for offset in range(0, len(queued), batch_size):
        api(client, "POST", f"{dataset_path}/chunks", json={"document_ids": queued[offset:offset + batch_size]})
    return len(missing), len(queued)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--export-dir", type=Path, help="Write one UTF-8 document per recipe with no network access")
    output.add_argument("--dataset-id", help="Upload to an existing RAGFlow dataset using a built-in parser")
    parser.add_argument("--base-url", default="http://127.0.0.1:9380", help="RAGFlow origin, without /api/v1")
    parser.add_argument("--input-dir", type=Path, help="Upload a restore-pack dataset directory instead of the default recipes")
    parser.add_argument("--limit", type=int, help="Process only the first N recipes or input documents for a trial run")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.dataset_id and not re.fullmatch(r"[A-Za-z0-9_-]+", args.dataset_id):
        parser.error("invalid dataset ID")

    if args.input_dir:
        if not args.dataset_id or not args.input_dir.is_dir():
            parser.error("--input-dir requires an existing directory and --dataset-id")
        inputs = sorted(
            path for path in args.input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".csv", ".md", ".txt"}
        )
        if not inputs:
            parser.error("no CSV, Markdown or text files found in --input-dir")
        documents = {path.name: path.read_bytes() for path in inputs[:args.limit]}
    else:
        catalog = RecipeCatalog.from_path(ROOT / "data/recipes.csv", ROOT / "data/recipe_metadata.json")
        documents = recipe_documents(catalog.all()[:args.limit])
    if args.export_dir:
        args.export_dir.mkdir(parents=True, exist_ok=True)
        for name, content in documents.items():
            (args.export_dir / name).write_bytes(content)
        print(f"Exported {len(documents)} documents.")
        return 0

    url = httpx.URL(args.base_url)
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.path != "/" or url.query or url.fragment:
        parser.error("--base-url must be an HTTP(S) origin")
    key = (os.environ.get("RAGFLOW_API_KEY") or getpass.getpass("RAGFlow API key: ")).strip()
    if not key:
        parser.error("RAGFLOW_API_KEY is required for upload")
    try:
        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=60, trust_env=False) as client:
            uploaded, queued = import_documents(client, args.dataset_id, documents)
    except (httpx.HTTPError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")
    print(f"Uploaded {uploaded} of {len(documents)} documents. Queued {queued} for parsing.")
    print("Check document parsing status in RAGFlow before enabling retrieval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
