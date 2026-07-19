"""
fallback_datasets.py
Hardcoded pool of verified, publicly accessible datasets organized by ML problem type.
Used when all LLM-suggested datasets fail and retries are exhausted.
"""

FALLBACK_DATASETS = {
    "classification": [
        {
            "name": "Iris Dataset",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
            "download_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
            "target_column": "species",
            "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
            "description": "Classic multiclass flower classification dataset",
            "source": "UCI",
        },
        {
            "name": "Wisconsin Breast Cancer",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
            "download_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
            "target_column": "diagnosis",
            "features": ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"],
            "description": "Binary classification of breast cancer tumors as malignant or benign",
            "source": "UCI",
        },
        {
            "name": "Heart Disease Dataset",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
            "download_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
            "target_column": "target",
            "features": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak"],
            "description": "Predict presence of heart disease from clinical features",
            "source": "UCI",
        },
        {
            "name": "Titanic Survival (GitHub)",
            "url": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
            "download_url": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
            "target_column": "Survived",
            "features": ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"],
            "description": "Classic binary classification predicting Titanic passenger survival",
            "source": "GitHub",
        },
    ],
    "regression": [
        {
            "name": "Boston Housing (GitHub)",
            "url": "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv",
            "download_url": "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv",
            "target_column": "medv",
            "features": ["crim", "zn", "indus", "chas", "nox", "rm", "age", "dis", "rad", "tax", "ptratio", "b", "lstat"],
            "description": "Predict median house value from neighborhood features",
            "source": "GitHub",
        },
        {
            "name": "Auto MPG Dataset",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data",
            "download_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data",
            "target_column": "mpg",
            "features": ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin"],
            "description": "Predict fuel efficiency of automobiles",
            "source": "UCI",
        },
        {
            "name": "Concrete Compressive Strength",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls",
            "download_url": "https://raw.githubusercontent.com/selva86/datasets/master/concrete.csv",
            "target_column": "strength",
            "features": ["cement", "slag", "ash", "water", "superplasticizer", "coarseaggregate", "fineaggregate", "age"],
            "description": "Predict compressive strength of concrete from mixture proportions",
            "source": "GitHub",
        },
    ],
    "clustering": [
        {
            "name": "Mall Customers",
            "url": "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv",
            "download_url": "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv",
            "target_column": "Spending Score (1-100)",
            "features": ["CustomerID", "Genre", "Age", "Annual Income (k$)", "Spending Score (1-100)"],
            "description": "Customer segmentation based on income and spending patterns",
            "source": "GitHub",
        },
        {
            "name": "Seeds Dataset",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt",
            "download_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt",
            "target_column": "variety",
            "features": ["area", "perimeter", "compactness", "kernel_length", "kernel_width", "asymmetry", "groove_length"],
            "description": "Geometric properties of wheat seeds for clustering",
            "source": "UCI",
        },
    ],
    "nlp": [
        {
            "name": "SMS Spam Collection",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
            "download_url": "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
            "target_column": "label",
            "features": ["message"],
            "description": "SMS message spam classification dataset",
            "source": "UCI",
        },
        {
            "name": "IMDB Movie Reviews (sample)",
            "url": "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv",
            "download_url": "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv",
            "target_column": "label",
            "features": ["tweet"],
            "description": "Twitter sentiment analysis dataset with binary labels",
            "source": "GitHub",
        },
    ],
    "anomaly_detection": [
        {
            "name": "KDD Cup 99 (10% sample, GitHub)",
            "url": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
            "download_url": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
            "target_column": "label",
            "features": ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes"],
            "description": "Network intrusion detection dataset for anomaly/attack classification",
            "source": "GitHub",
        },
        {
            "name": "Credit Card Fraud (sample)",
            "url": "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
            "download_url": "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
            "target_column": "Class",
            "features": ["Time", "V1", "V2", "V3", "V4", "V5", "Amount"],
            "description": "Credit card transaction fraud detection",
            "source": "GitHub",
        },
    ],
    "time_series": [
        {
            "name": "Air Passengers",
            "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv",
            "download_url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv",
            "target_column": "Passengers",
            "features": ["Month"],
            "description": "Monthly airline passenger counts for time series forecasting",
            "source": "GitHub",
        },
        {
            "name": "Daily Minimum Temperatures",
            "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv",
            "download_url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv",
            "target_column": "Temp",
            "features": ["Date"],
            "description": "Daily minimum temperatures in Melbourne for forecasting",
            "source": "GitHub",
        },
    ],
}


def get_fallback_dataset(problem_type: str) -> dict | None:
    """
    Return the first available fallback dataset for the given problem type.

    Args:
        problem_type: One of classification, regression, clustering, nlp,
                      anomaly_detection, time_series (case-insensitive).

    Returns:
        A dataset dict or None if no fallback exists for that type.
    """
    key = problem_type.lower().replace(" ", "_")
    # Try exact match first, then partial match
    candidates = FALLBACK_DATASETS.get(key)
    if not candidates:
        for k, v in FALLBACK_DATASETS.items():
            if k in key or key in k:
                candidates = v
                break
    if not candidates:
        # Default to classification as last resort
        candidates = FALLBACK_DATASETS.get("classification", [])
    return candidates[0] if candidates else None


def get_all_fallbacks_for_type(problem_type: str) -> list[dict]:
    """
    Return ALL available fallback datasets for the given problem type.

    Unlike get_fallback_dataset() which returns only the first match, this
    returns the full list so the caller can cycle through all of them during
    retry loops.

    Args:
        problem_type: One of classification, regression, clustering, nlp,
                      anomaly_detection, time_series (case-insensitive).

    Returns:
        A list of dataset dicts (possibly empty).
    """
    key = problem_type.lower().replace(" ", "_")
    # Try exact match first, then partial match
    candidates = FALLBACK_DATASETS.get(key)
    if not candidates:
        for k, v in FALLBACK_DATASETS.items():
            if k in key or key in k:
                candidates = v
                break
    if not candidates:
        # Default to classification as last resort
        candidates = FALLBACK_DATASETS.get("classification", [])
    return list(candidates) if candidates else []


def verify_fallback_urls() -> dict:
    """
    Check which hardcoded fallback URLs are still alive.

    Runs a HEAD (then GET) request against each URL in FALLBACK_DATASETS.
    Intended to be called once at startup for diagnostics.

    Returns:
        Dict mapping problem_type -> list of dicts with:
            name, url, alive (bool), status_code
    """
    import urllib.request
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    report = {}
    for ptype, datasets in FALLBACK_DATASETS.items():
        report[ptype] = []
        for ds in datasets:
            url = ds.get("download_url", ds.get("url", ""))
            name = ds.get("name", "Unknown")
            alive = False
            status_code = 0

            for method in ("HEAD", "GET"):
                try:
                    req = urllib.request.Request(url, method=method)
                    req.add_header("User-Agent", "Mozilla/5.0")
                    resp = urllib.request.urlopen(req, timeout=10, context=ctx)
                    status_code = resp.status
                    alive = resp.status == 200
                    if alive:
                        break
                except Exception:
                    continue

            status_icon = "✓" if alive else "✗"
            report[ptype].append({
                "name": name,
                "url": url,
                "alive": alive,
                "status_code": status_code,
            })

    return report


def print_fallback_health_report():
    """Print a formatted health report of all fallback dataset URLs."""
    print("\n" + "=" * 60)
    print("  Fallback Dataset URL Health Check")
    print("=" * 60)

    report = verify_fallback_urls()
    total = 0
    alive_count = 0

    for ptype, entries in report.items():
        print(f"\n  [{ptype.upper()}]")
        for entry in entries:
            total += 1
            icon = "✓" if entry["alive"] else "✗"
            if entry["alive"]:
                alive_count += 1
            print(f"    {icon} {entry['name']}")
            if not entry["alive"]:
                print(f"      URL: {entry['url']}")
                print(f"      Status: {entry['status_code'] or 'unreachable'}")

    print(f"\n  Summary: {alive_count}/{total} URLs alive")
    print("=" * 60)
