import json
from pathlib import Path

import httpx

from app.catalog import RecipeCatalog
from app.retrieval import RagFlowRetriever
from scripts.ragflow_import import import_documents, recipe_documents


def test_export_keeps_catalog_ids_in_text_and_document_name():
    data = Path(__file__).resolve().parents[1] / "data"
    catalog = RecipeCatalog.from_path(data / "recipes.csv", data / "recipe_metadata.json")
    docs = recipe_documents(catalog.all())
    assert len(docs) == 2000
    for name, content in docs.items():
        rid = catalog.get(name.removesuffix(".txt")).id
        assert RagFlowRetriever._candidate_id({"content": content.decode("utf-8")}) == rid
        assert RagFlowRetriever._candidate_id({"document_name": name}) == rid


def test_ragflow_import_uploads_and_queues_in_batches_without_reuploading():
    docs = {"recipe-01.txt": b"recipe 01", "recipe-02.txt": b"recipe 02", "recipe-03.txt": b"recipe 03"}
    stored = {"recipe-01.txt": {"id": "one", "name": "recipe-01.txt", "run": "0"}}
    parsed = []

    def handle(request):
        assert request.headers["authorization"] == "Bearer test-placeholder"
        path = request.url.path
        if path.endswith("/documents") and request.method == "GET":
            page = int(request.url.params["page"])
            return httpx.Response(200, json={"code": 0, "data": {"docs": list(stored.values()) if page == 1 else []}})
        if path.endswith("/documents"):
            content = request.read()
            assert b'name="file"; filename="recipe-01.txt"' not in content
            uploaded = []
            for name in docs.keys() - stored.keys():
                if f'filename="{name}"'.encode() in content:
                    assert docs[name] in content
                    stored[name] = {"id": name, "name": name, "run": "UNSTART"}
                    uploaded.append(stored[name])
            assert len(uploaded) == 1
            return httpx.Response(200, json={"code": 0, "data": uploaded})
        assert path.endswith("/chunks")
        ids = json.loads(request.read())["document_ids"]
        assert len(ids) == 1 and ids[0] not in parsed
        parsed.extend(ids)
        for row in stored.values():
            if row["id"] in ids:
                row["run"] = "RUNNING"
        return httpx.Response(200, json={"code": 0})

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handle),
                      headers={"Authorization": "Bearer test-placeholder"}) as client:
        assert import_documents(client, "example", docs, batch_size=1) == (2, 3)
        assert import_documents(client, "example", docs, batch_size=1) == (0, 0)
    assert set(parsed) == {"one", "recipe-02.txt", "recipe-03.txt"}
