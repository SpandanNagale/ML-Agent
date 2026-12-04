"""
web_searcher.py
Standalone module for searching datasets across multiple sources:
  - DuckDuckGo (primary web search, no API key)
  - UCI ML Repository REST API
  - HuggingFace Datasets API
  - Kaggle Datasets API (requires kaggle.json credentials)
  - URL validation and ranking by file size
"""

import json
import os
import urllib.request
import urllib.parse
import urllib.error
import ssl
from typing import Optional


# ---------------------------------------------------------------------------
# DuckDuckGo Search (primary web search engine)
# ---------------------------------------------------------------------------

def search_duckduckgo(query: str, max_results: int = 5) -> list[dict]:
    """
    Search DuckDuckGo using the duckduckgo-search library.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return.

    Returns:
        List of dicts with keys: title, url, source ("DuckDuckGo").
    """
    results = []
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
            for hit in hits:
                results.append({
                    "title": hit.get("title", ""),
                    "url": hit.get("href", hit.get("link", "")),
                    "snippet": hit.get("body", ""),
                    "source": "DuckDuckGo",
                })
    except ImportError:
        print("    [WARN] duckduckgo-search not installed. Run: pip install duckduckgo-search")
    except Exception as e:
        print(f"    [WARN] DuckDuckGo search failed: {e}")
    return results


# ---------------------------------------------------------------------------
# UCI ML Repository REST API
# ---------------------------------------------------------------------------

def _uci_get(url: str) -> dict:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "Mozilla/5.0 ML-Pipeline-Agent/1.0")
    resp = urllib.request.urlopen(req, timeout=15, context=ctx)
    return json.loads(resp.read().decode("utf-8"))


# Words that say nothing about which dataset is meant; matching them finds noise
# ("dataset" matches dozens of names, "build" matches "Residential Building").
_UCI_STOPWORDS = {
    "build", "create", "train", "make", "model", "models", "classifier", "classify",
    "classification", "regression", "predict", "prediction", "predicts", "dataset",
    "datasets", "data", "report", "test", "accuracy", "using", "with", "from", "that",
    "their", "which", "whether", "machine", "learning", "detection", "detect", "analysis",
}


def _uci_name_matches(keyword: str, base: str) -> list[dict]:
    """UCI's search matches dataset names. Try the whole keyword first, then each
    meaningful word, keeping only datasets whose name contains that word as a whole
    word, in the order the words appear in the keyword."""
    phrase = keyword.strip()
    if phrase:
        hits = _uci_get(f"{base}/datasets/list?search={urllib.parse.quote(phrase)}").get("data") or []
        if hits:
            return hits
    found, seen = [], set()
    words = [w.strip(".,;:!?()\"'").lower() for w in keyword.split()]
    for word in dict.fromkeys(w for w in words if len(w) > 3 and w not in _UCI_STOPWORDS):
        data = _uci_get(f"{base}/datasets/list?search={urllib.parse.quote(word)}")
        for hit in data.get("data") or []:
            name_words = {t.strip(".,()-").lower() for t in str(hit.get("name", "")).split()}
            if word in name_words and hit["id"] not in seen:
                seen.add(hit["id"])
                found.append(hit)
    return found


def search_uci_api(keyword: str, problem_type: str = "", max_results: int = 5) -> list[dict]:
    """
    Search the UCI ML Repository via its public REST API.

    The API (archive.ics.uci.edu/api; the old archive-beta host is gone) matches dataset
    *names*, so the keyword is searched alone, then word by word if that finds nothing.
    Each hit's detail record gives a direct CSV download URL and the target column.

    Args:
        keyword: Search keyword (e.g. "iris" or "heart disease").
        problem_type: Kept for compatibility; the name search cannot filter on it.
        max_results: How many matches to fetch details for.

    Returns:
        List of dicts with keys: id, name, url, download_url, description, source,
        target_column.
    """
    results = []
    base = "https://archive.ics.uci.edu/api"
    try:
        hits = _uci_name_matches(keyword, base)
        for hit in hits[:max_results]:
            detail = _uci_get(f"{base}/dataset?id={hit['id']}").get("data") or {}
            data_url = detail.get("data_url")
            if not data_url:  # no tabular CSV for this dataset (images, text, ...)
                continue
            target = detail.get("target_col") or []
            results.append({
                "id": detail.get("uci_id", hit["id"]),
                "name": detail.get("name", hit.get("name", "Unknown")),
                "url": detail.get("repository_url", f"https://archive.ics.uci.edu/dataset/{hit['id']}"),
                "download_url": data_url,
                "description": (detail.get("abstract") or "").strip()[:200],
                "source": "UCI API",
                "target_column": target[0] if target else "",
            })
    except urllib.error.URLError as e:
        print(f"    [WARN] UCI API request failed: {e}")
    except Exception as e:
        print(f"    [WARN] UCI API search error: {e}")
    return results


# ---------------------------------------------------------------------------
# HuggingFace Datasets API
# ---------------------------------------------------------------------------

def search_huggingface_api(keyword: str, task_type: str = "") -> list[dict]:
    """
    Search HuggingFace Datasets via their public API.

    Args:
        keyword: Search keyword.
        task_type: Optional task filter (e.g. "text-classification", "tabular-classification").

    Returns:
        List of dicts with keys: name, url, description, source.
    """
    results = []
    try:
        params = f"search={urllib.parse.quote(keyword)}"
        if task_type:
            params += f"&filter={urllib.parse.quote(task_type)}"
        api_url = f"https://huggingface.co/api/datasets?{params}&limit=10"

        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        req = urllib.request.Request(api_url)
        req.add_header("User-Agent", "Mozilla/5.0 ML-Pipeline-Agent/1.0")
        resp = urllib.request.urlopen(req, timeout=15, context=ctx)
        data = json.loads(resp.read().decode("utf-8"))

        for ds in data[:10]:
            ds_id = ds.get("id", ds.get("_id", ""))
            ds_name = ds_id.split("/")[-1] if "/" in ds_id else ds_id
            description = ds.get("description", ds.get("cardData", {}).get("dataset_info", {}).get("description", ""))

            # Raw file URL pattern for CSV downloads
            download_url = f"https://huggingface.co/datasets/{ds_id}/resolve/main/data/train.csv"

            results.append({
                "name": ds_name,
                "full_id": ds_id,
                "url": f"https://huggingface.co/datasets/{ds_id}",
                "download_url": download_url,
                "description": str(description)[:200] if description else "",
                "source": "HuggingFace",
            })
    except Exception as e:
        print(f"    [WARN] HuggingFace API search error: {e}")
    return results


# ---------------------------------------------------------------------------
# Kaggle Datasets API
# ---------------------------------------------------------------------------

def _load_kaggle_credentials(kaggle_json_path: str = None) -> tuple[str, str]:
    """
    Load Kaggle API credentials from kaggle.json.

    Args:
        kaggle_json_path: Explicit path to kaggle.json.
                          Falls back to standard locations if not provided.

    Returns:
        Tuple of (username, key) or ("", "") if not found.
    """
    search_paths = []
    if kaggle_json_path:
        search_paths.append(kaggle_json_path)

    # Standard locations
    search_paths.extend([
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle.json"),
        os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json"),
    ])

    for path in search_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    creds = json.load(f)
                username = creds.get("username", "")
                key = creds.get("key", "")
                if username and key:
                    return username, key
            except Exception:
                continue
    return "", ""


def search_kaggle_api(keyword: str, problem_type: str = "",
                      kaggle_json_path: str = None, max_results: int = 5) -> list[dict]:
    """
    Search Kaggle Datasets via the Kaggle API (requires kaggle.json credentials).

    Uses the Kaggle REST API directly with HTTP basic auth — does NOT require
    the `kaggle` pip package.

    Args:
        keyword: Search keyword.
        problem_type: Optional problem type for refined search.
        kaggle_json_path: Explicit path to kaggle.json file.
        max_results: Maximum number of results.

    Returns:
        List of dicts with keys: name, url, download_url, description, size, source.
    """
    results = []
    username, key = _load_kaggle_credentials(kaggle_json_path)
    if not username or not key:
        print("    [WARN] Kaggle credentials not found. Skipping Kaggle search.")
        return results

    try:
        search_term = f"{keyword} {problem_type}".strip()
        encoded = urllib.parse.quote(search_term)
        api_url = (
            f"https://www.kaggle.com/api/v1/datasets/list?"
            f"search={encoded}&filetype=csv&maxSize=104857600&page=1&pageSize={max_results}"
        )

        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        req = urllib.request.Request(api_url)
        req.add_header("User-Agent", "Mozilla/5.0 ML-Pipeline-Agent/1.0")

        # Basic auth for Kaggle API
        import base64
        credentials = base64.b64encode(f"{username}:{key}".encode()).decode()
        req.add_header("Authorization", f"Basic {credentials}")

        resp = urllib.request.urlopen(req, timeout=20, context=ctx)
        data = json.loads(resp.read().decode("utf-8"))

        for ds in data[:max_results]:
            ref = ds.get("ref", "")
            title = ds.get("title", ds.get("name", "Unknown"))
            subtitle = ds.get("subtitle", "")
            total_bytes = ds.get("totalBytes", 0)

            # Kaggle download URL (requires API auth, but we can try)
            download_url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"

            results.append({
                "name": title,
                "kaggle_ref": ref,
                "url": f"https://www.kaggle.com/datasets/{ref}",
                "download_url": download_url,
                "description": subtitle[:200] if subtitle else "",
                "size_bytes": total_bytes,
                "source": "Kaggle",
            })
    except Exception as e:
        print(f"    [WARN] Kaggle API search error: {e}")
    return results


def download_kaggle_dataset(kaggle_ref: str, output_dir: str = "outputs",
                            kaggle_json_path: str = None) -> str:
    """
    Download a Kaggle dataset using API credentials.

    Args:
        kaggle_ref: Dataset reference (e.g. "uciml/iris").
        output_dir: Directory to save the downloaded file.
        kaggle_json_path: Explicit path to kaggle.json.

    Returns:
        Path to downloaded file, or empty string on failure.
    """
    username, key = _load_kaggle_credentials(kaggle_json_path)
    if not username or not key:
        print("    [WARN] Kaggle credentials not found. Cannot download.")
        return ""

    try:
        import base64
        import zipfile
        import io

        os.makedirs(output_dir, exist_ok=True)
        api_url = f"https://www.kaggle.com/api/v1/datasets/download/{kaggle_ref}"

        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        req = urllib.request.Request(api_url)
        req.add_header("User-Agent", "Mozilla/5.0 ML-Pipeline-Agent/1.0")
        credentials = base64.b64encode(f"{username}:{key}".encode()).decode()
        req.add_header("Authorization", f"Basic {credentials}")

        print(f"    Downloading Kaggle dataset '{kaggle_ref}'...")
        resp = urllib.request.urlopen(req, timeout=120, context=ctx)
        data = resp.read()

        # Kaggle returns zipped data
        zip_path = os.path.join(output_dir, "kaggle_download.zip")
        with open(zip_path, "wb") as f:
            f.write(data)

        # Extract CSV files
        csv_path = ""
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_files = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if csv_files:
                # Pick the largest CSV (most likely the main dataset)
                largest = max(csv_files, key=lambda n: zf.getinfo(n).file_size)
                zf.extract(largest, output_dir)
                extracted = os.path.join(output_dir, largest)
                # Rename to dataset.csv
                csv_path = os.path.join(output_dir, "dataset.csv")
                if os.path.exists(csv_path):
                    os.remove(csv_path)
                os.rename(extracted, csv_path)
                print(f"    Extracted: {largest} -> dataset.csv")
            else:
                # Extract all and hope for the best
                zf.extractall(output_dir)
                print(f"    Extracted {len(zf.namelist())} files to {output_dir}")

        # Cleanup zip
        if os.path.exists(zip_path):
            os.remove(zip_path)

        return csv_path
    except Exception as e:
        print(f"    [WARN] Kaggle dataset download failed: {e}")
        return ""


# ---------------------------------------------------------------------------
# URL Validation & Ranking
# ---------------------------------------------------------------------------

def _validate_url(url: str) -> dict:
    """
    Validate a single URL with HEAD request, falling back to GET.

    Returns:
        Dict with keys: url, valid (bool), status_code, content_length, content_type.
    """
    result = {
        "url": url,
        "valid": False,
        "status_code": 0,
        "content_length": 0,
        "content_type": "",
    }

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method)
            req.add_header("User-Agent", "Mozilla/5.0")
            resp = urllib.request.urlopen(req, timeout=10, context=ctx)
            result["status_code"] = resp.status
            result["valid"] = resp.status == 200
            result["content_length"] = int(resp.headers.get("Content-Length", 0))
            result["content_type"] = resp.headers.get("Content-Type", "")
            if result["valid"]:
                break
        except Exception:
            continue

    return result


def validate_and_rank_urls(url_list: list[dict]) -> list[dict]:
    """
    Validate a list of candidate dataset entries and rank by file size (smaller first).

    Each entry should have at least a 'url' or 'download_url' key.

    Args:
        url_list: List of dataset dicts with URL fields.

    Returns:
        Filtered list of only valid entries, ranked by content_length ascending
        (prefer smaller datasets for faster training).
    """
    validated = []
    for entry in url_list:
        url = entry.get("download_url", entry.get("url", ""))
        if not url:
            continue

        print(f"    Validating: {url[:80]}... ", end="", flush=True)
        result = _validate_url(url)

        if result["valid"]:
            entry["_validated"] = True
            entry["_content_length"] = result["content_length"]
            entry["_content_type"] = result["content_type"]
            print("OK")
            validated.append(entry)
        else:
            print("FAILED")

    # Rank by file size (ascending) — prefer smaller datasets for speed
    # Entries with unknown size (0) go last
    validated.sort(key=lambda x: (x.get("_content_length", 0) == 0, x.get("_content_length", 0)))

    return validated


# ---------------------------------------------------------------------------
# Aggregated Multi-Source Search
# ---------------------------------------------------------------------------

def search_all_sources(domain: str, problem_type: str,
                       kaggle_json_path: str = None, query: str = "") -> dict:
    """
    Search all available sources for datasets matching the domain and problem type.

    Args:
        domain: Problem domain (e.g. "cybersecurity", "healthcare").
        problem_type: ML problem type (e.g. "classification", "regression").
        kaggle_json_path: Path to kaggle.json credentials file.

    Returns:
        Dict with keys for each source, each containing a list of results:
        {
            "duckduckgo": [...],
            "uci": [...],
            "huggingface": [...],
            "kaggle": [...],
        }
    """
    all_results = {
        "duckduckgo": [],
        "uci": [],
        "huggingface": [],
        "kaggle": [],
    }

    # DuckDuckGo — multiple targeted queries
    print("    Searching DuckDuckGo...")
    queries = [
        f"{domain} dataset CSV download filetype:csv",
        f"{problem_type} {domain} benchmark dataset site:github.com",
        f"site:archive.ics.uci.edu {domain}",
    ]
    seen_urls = set()
    for q in queries:
        hits = search_duckduckgo(q, max_results=5)
        for hit in hits:
            if hit["url"] not in seen_urls:
                seen_urls.add(hit["url"])
                all_results["duckduckgo"].append(hit)

    # UCI API
    print("    Searching UCI ML Repository API...")
    all_results["uci"] = search_uci_api(domain, problem_type)
    if not all_results["uci"] and query:
        # UCI matches dataset names; a broad domain ("healthcare") rarely is one, the
        # problem statement's own words ("iris", "wine") often are.
        all_results["uci"] = search_uci_api(query, problem_type)

    # HuggingFace
    print("    Searching HuggingFace Datasets API...")
    # Map problem types to HuggingFace task tags
    hf_task_map = {
        "classification": "tabular-classification",
        "regression": "tabular-regression",
        "nlp": "text-classification",
        "anomaly_detection": "tabular-classification",
        "time_series": "time-series-forecasting",
        "clustering": "",
        "computer_vision": "image-classification",
    }
    hf_task = hf_task_map.get(problem_type.lower(), "")
    all_results["huggingface"] = search_huggingface_api(domain, hf_task)

    # Kaggle
    print("    Searching Kaggle API...")
    all_results["kaggle"] = search_kaggle_api(
        domain, problem_type, kaggle_json_path=kaggle_json_path
    )

    return all_results
