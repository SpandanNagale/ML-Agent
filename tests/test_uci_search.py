"""UCI search: whole-word name matching, no network (the API is faked)."""
import web_searcher

NAMES = {
    "build": [{"id": 437, "name": "Residential Building"}],
    "iris": [{"id": 53, "name": "Iris"}],
    "species": [{"id": 241, "name": "One-hundred plant species leaves data set"}],
}


def fake_get(url: str) -> dict:
    if "/datasets/list?search=" in url:
        term = url.split("search=", 1)[1].replace("%20", " ")
        return {"data": NAMES.get(term, [])}
    ds_id = int(url.rsplit("=", 1)[1])
    name = next(h["name"] for hits in NAMES.values() for h in hits if h["id"] == ds_id)
    return {"data": {"uci_id": ds_id, "name": name, "data_url": f"https://x/{ds_id}/data.csv",
                     "target_col": ["class"], "abstract": ""}}


def test_problem_statement_finds_the_named_dataset_first(monkeypatch):
    monkeypatch.setattr(web_searcher, "_uci_get", fake_get)
    results = web_searcher.search_uci_api("Build a classifier for the iris flower species dataset")
    assert [r["name"] for r in results] == ["Iris", "One-hundred plant species leaves data set"]
    assert results[0]["download_url"] == "https://x/53/data.csv"
    assert results[0]["target_column"] == "class"
