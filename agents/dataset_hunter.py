"""
Agent 2: DatasetHunterAgent — gemma4 + web search
Single responsibility: Find and deliver a verified, downloadable dataset.
Searches DuckDuckGo, UCI API, HuggingFace API, and Kaggle API.
Validates every URL. Retries up to 5 times with different queries.
Falls back to hardcoded datasets if web search fails.
"""

import os
import urllib.request
from agents.base_agent import BaseAgent, GEMMA4
from models.problem_spec import ProblemSpec

# Import the existing web search utilities
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from web_searcher import (
    search_all_sources, validate_and_rank_urls, download_kaggle_dataset
)
from fallback_datasets import get_fallback_dataset, get_all_fallbacks_for_type


class DatasetHunterAgent(BaseAgent):
    agent_name = "DatasetHunterAgent"
    model = GEMMA4
    system_prompt = """You are an expert Dataset Hunter. Your ONLY job is to find the best 
publicly available dataset for a given ML problem.

You evaluate datasets based on:
1. Relevance to the problem domain and type
2. Data quality (completeness, size, format)
3. Accessibility (direct download URL required)
4. Suitability for the specified problem type

IMPORTANT RULES:
- The "download_url" MUST be a direct HTTP/HTTPS URL to a CSV or ZIP file
- Do NOT use Kaggle API download commands (they require auth)
- PREFER datasets from confirmed working URLs provided to you
- If you pick from a provided list, use the EXACT URL given

You do NOT generate code. You ONLY find and evaluate datasets.
Always respond with valid JSON."""

    def hunt(self, problem_spec: ProblemSpec, kaggle_json_path: str = None,
             max_retries: int = 5) -> list[dict]:
        """Search for datasets across multiple sources with retry logic.
        
        Args:
            problem_spec: The problem specification from ProblemAnalystAgent.
            kaggle_json_path: Path to kaggle.json for Kaggle API access.
            max_retries: Maximum number of search attempts with different queries.
            
        Returns:
            List of verified dataset dicts, ranked by suitability.
        """
        domain = problem_spec.domain
        problem_type = problem_spec.problem_type

        for attempt in range(max_retries):
            print(f"  [DatasetHunter] Search attempt {attempt + 1}/{max_retries}...")

            # --- Step 1: Multi-source web search ---
            print("  [Web Search] Searching multiple sources for datasets...")
            search_results = search_all_sources(
                domain=domain,
                problem_type=problem_type,
                kaggle_json_path=kaggle_json_path,
                query=problem_spec.problem_statement,
            )

            # Collect all candidates
            all_candidates = []
            for source_key in ("duckduckgo", "uci", "huggingface", "kaggle"):
                for entry in search_results.get(source_key, []):
                    all_candidates.append(entry)

            print(f"  [Web Search] Found {len(all_candidates)} candidate(s) across all sources.")

            # --- Step 2: Validate URLs ---
            verified_urls = []
            if all_candidates:
                print("  [Validation] Checking which URLs are reachable...")
                verified_urls = validate_and_rank_urls(all_candidates)
                print(f"  [Validation] {len(verified_urls)} URL(s) passed validation.")

            # --- Step 3: Ask LLM to rank and select ---
            if verified_urls:
                url_summary_lines = []
                for i, v in enumerate(verified_urls[:15], 1):
                    url_summary_lines.append(
                        f"  {i}. [{v.get('source', '?')}] {v.get('name', v.get('title', 'Unknown'))} — "
                        f"{v.get('download_url', v.get('url', 'N/A'))}"
                    )
                url_summary = "\n".join(url_summary_lines)

                prompt = f"""For this ML problem, suggest the best 3 public datasets.

Here are CONFIRMED WORKING dataset URLs I found via web search:
{url_summary}

IMPORTANT: Use the EXACT URLs from this list when possible.

Problem: {problem_spec.problem_statement}
Problem Type: {problem_type}
Domain: {domain}
Expected features: {problem_spec.expected_feature_types}
Expected data volume: {problem_spec.expected_data_volume}

Return JSON:
{{
  "datasets": [
    {{
      "name": "Dataset Name",
      "source": "DuckDuckGo|UCI API|HuggingFace|Kaggle|GitHub|Other",
      "url": "https://direct-download-link",
      "download_url": "https://direct-download-link",
      "description": "What this dataset contains",
      "size": "approximate size (rows x cols)",
      "features": ["feature1", "feature2"],
      "target_column": "name of the label/target column",
      "pros": ["pro1", "pro2"],
      "cons": ["con1"],
      "suitability_score": 8
    }}
  ]
}}"""
            else:
                prompt = f"""For this ML problem, suggest 3 suitable public datasets with DIRECT download URLs.

Problem: {problem_spec.problem_statement}
Problem Type: {problem_type}
Domain: {domain}

IMPORTANT: URLs must work with urllib.request.urlretrieve() directly, no login required.

Return JSON:
{{
  "datasets": [
    {{
      "name": "Dataset Name",
      "source": "UCI|GitHub|HuggingFace|Government|Other",
      "url": "https://direct-download-link",
      "download_url": "https://direct-download-link",
      "description": "What this dataset contains",
      "size": "approximate size (rows x cols)",
      "features": ["feature1", "feature2"],
      "target_column": "name of the label/target column",
      "pros": ["pro1", "pro2"],
      "cons": ["con1"],
      "suitability_score": 8
    }}
  ]
}}"""

            result = self._get_json_response(prompt)
            datasets = result.get("datasets", [])

            # --- Step 4: Validate each suggested URL ---
            validated = []
            for ds in datasets:
                url = ds.get('download_url', ds.get('url', ''))
                print(f"    Validating URL for '{ds.get('name', '?')}'... ", end="")
                if url and self._validate_url(url):
                    print("OK")
                    ds['_found_via'] = 'verified'
                    # Carry over kaggle_ref from original search results
                    if verified_urls:
                        for orig in verified_urls:
                            orig_url = orig.get('download_url', orig.get('url', ''))
                            if orig_url == url and orig.get('kaggle_ref'):
                                ds['kaggle_ref'] = orig['kaggle_ref']
                                break
                    validated.append(ds)
                else:
                    print("FAILED")

            if validated:
                return validated

            # Refine search query for retry
            if attempt < max_retries - 1:
                domain = f"{domain} {problem_spec.target_variable} dataset"
                print(f"  [DatasetHunter] No validated datasets. Refining query...")

        # --- Fallback to hardcoded datasets ---
        print("  [DatasetHunter] All search attempts exhausted. Using fallback datasets...")
        fallbacks = get_all_fallbacks_for_type(problem_type)
        if fallbacks:
            return fallbacks

        return []

    def _validate_url(self, url: str) -> bool:
        """Validate a URL with HEAD request and 10-second timeout."""
        try:
            req = urllib.request.Request(url, method='HEAD')
            req.add_header('User-Agent', 'Mozilla/5.0')
            resp = urllib.request.urlopen(req, timeout=10)
            return resp.status == 200
        except Exception:
            try:
                req = urllib.request.Request(url, method='GET')
                req.add_header('User-Agent', 'Mozilla/5.0')
                resp = urllib.request.urlopen(req, timeout=10)
                return resp.status == 200
            except Exception:
                return False

    def download_kaggle(self, kaggle_ref: str, output_dir: str = "outputs",
                        kaggle_json_path: str = None) -> str:
        """Download a Kaggle dataset using API credentials."""
        return download_kaggle_dataset(kaggle_ref, output_dir, kaggle_json_path)
