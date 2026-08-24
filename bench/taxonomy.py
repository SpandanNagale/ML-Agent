"""
Failure taxonomy. Every non-success run gets classified into exactly one of
CATEGORIES, based on (in priority order): an explicit BenchFailure raised by
the competitor, a process-level signal from the isolation layer (timeout/oom),
or a best-effort heuristic match against the exception type/message/traceback.
"unknown" is the deliberate catch-all — not every real failure fits cleanly,
and forcing one would make the taxonomy dishonest.
"""
import re
import traceback as tb_module

CATEGORIES = (
    "data_loading",
    "schema_inference",
    "feature_engineering",
    "model_fit",
    "serialization",
    "llm_refusal",
    "llm_malformed_output",
    "timeout",
    "oom",
    "unknown",
)


class BenchFailure(Exception):
    """Competitors raise this to self-classify precisely instead of relying
    on the best-effort heuristics below."""

    def __init__(self, category: str, message: str):
        if category not in CATEGORIES:
            raise ValueError(f"Unknown failure category: {category!r}")
        self.category = category
        super().__init__(message)


# (regex over "ExceptionType: message", case-insensitive) -> category
_HEURISTICS: list[tuple[str, str]] = [
    (r"DataIntegrityError|FileNotFoundError|URLError|HTTPError|ConnectionError.*openml|"
     r"OpenMLServerException", "data_loading"),
    (r"Could not load dataset|UnicodeDecodeError|ParserError|EmptyDataError", "schema_inference"),
    (r"unseen (labels?|categor(y|ies))|could not convert string to float|"
     r"Input contains NaN|Found unknown categories|KeyError.*column", "feature_engineering"),
    (r"ConvergenceWarning|LightGBMError|XGBoostError|did not converge|"
     r"ValueError.*(shape|dimension)|fit\(\)", "model_fit"),
    (r"PicklingError|joblib|UnpicklingError|EOFError.*pickle", "serialization"),
    (r"I('m| am) sorry, (I|but I)|I cannot (assist|help|comply)|as an AI language model", "llm_refusal"),
    (r"Invalid JSON from|JSONDecodeError|malformed JSON|expecting value", "llm_malformed_output"),
    (r"MemoryError|Killed|OutOfMemory|std::bad_alloc", "oom"),
    (r"TimeoutExpired|TimeoutError|timed out", "timeout"),
]


def classify(exc: BaseException) -> tuple[str, str]:
    """Returns (category, full_traceback_string)."""
    tb_str = "".join(tb_module.format_exception(type(exc), exc, exc.__traceback__))

    if isinstance(exc, BenchFailure):
        return exc.category, tb_str

    haystack = f"{type(exc).__name__}: {exc}\n{tb_str}"
    for pattern, category in _HEURISTICS:
        if re.search(pattern, haystack, re.IGNORECASE):
            return category, tb_str

    return "unknown", tb_str
