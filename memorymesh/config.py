"""Constants, thresholds and the attribute registry (PLAN.md §5, §6)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Default trust by source kind (PLAN.md §5, `sources`).
TRUST_DEFAULTS = {"document": 0.9, "sensor": 0.85, "human": 0.7, "chat": 0.4}

# R6: a single-source fact is disputed when trust(new) < confidence(active) - TRUST_GAP.
TRUST_GAP = 0.3

# Fuzzy attribute matching (PLAN.md §6.2).
ATTR_SAME_RATIO = 0.85   # at or above: same attribute
ATTR_GRAY_RATIO = 0.60   # between gray and same: ask the LLM if available, else new attribute

# Words that name a context in free text, mapped to the stored context (extractor and query parser).
CONTEXT_ALIASES = {"production": "production", "prod": "production", "staging": "staging",
                   "stage": "staging", "development": "development", "dev": "development",
                   "test": "test", "qa": "qa"}

# Slot defaults.
GLOBAL_CONTEXT = "global"
DEFAULT_CARDINALITY = "single"
DEFAULT_VALUE_TYPE = "text"

STATUSES = ("ACTIVE", "HISTORICAL", "DISPUTED")
ACTIONS = ("ADD", "REPLACE", "MODIFY", "COEXIST", "REJECT")
LINK_TYPES = ("SUPERSEDES", "REFINES", "CONTRADICTS", "PRECEDES")

# Attribute registry. data/demo_facts.json repeats this so the dataset is self-contained;
# tests/test_config.py asserts the two copies match.
ATTRIBUTES = {
    "python_version": {
        "cardinality": "single", "value_type": "version",
        "aliases": ["py version", "python", "python ver", "py"],
    },
    "python_wheel_target": {
        "cardinality": "single", "value_type": "version",
        "aliases": ["wheel target", "wheel python"],
    },
    "os": {
        "cardinality": "single", "value_type": "text",
        "aliases": ["operating system", "os version"],
    },
    "database": {
        "cardinality": "single", "value_type": "text",
        "aliases": ["db", "db engine", "database engine"],
    },
    "chat_tools": {
        "cardinality": "multi", "value_type": "text",
        "aliases": ["chat tool", "messaging", "chat"],
    },
}
