"""Verify an independently started release over HTTP."""
import argparse
import json
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8003")
    base = parser.parse_args().base.rstrip("/")
    client = build_opener(ProxyHandler({}))
    with client.open(base + "/health", timeout=20) as response:
        health = json.load(response)
    status = health["nutrition_evidence_status"]
    assert status["accepted"] == health["recipe_count"] == 2000, status
    body = json.dumps({"message": "推荐三道粤菜晚餐", "diner_count": 1, "output_mode": "interactive"}).encode()
    request = Request(base + "/api/v1/chat", data=body, headers={"Content-Type": "application/json"})
    with client.open(request, timeout=45) as response:
        menu = json.load(response)["recommendation"]
    assert len(menu["dishes"]) == 3 and all("粤菜" in dish["cuisines"] for dish in menu["dishes"]), menu
    print("HTTP smoke check passed", status["accepted"], "nutrition records,", len(menu["dishes"]), "Cantonese dishes")


if __name__ == "__main__":
    main()
