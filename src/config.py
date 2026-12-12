"""Central configuration (plan v3): paths, versions and the plan's fixed constants. Notebooks import from here;
nothing in a notebook hardcodes a path, a size or a level."""
import os
from pathlib import Path

PROJECT = "APPEALBOUND"
REPO_NAME = "appealbound-research"
GH_USER = "anasbiswas1"

DRIVE_ROOT = Path(os.environ.get("APPEALBOUND_DRIVE_ROOT", "/content/drive/MyDrive/APPEALBOUND_Research"))
REPO_DIR = Path(os.environ.get("APPEALBOUND_REPO_ROOT", str(DRIVE_ROOT / REPO_NAME)))
SECRETS = DRIVE_ROOT / ".secrets"

NOTEBOOKS = REPO_DIR / "notebooks"
SRC = REPO_DIR / "src"
REPORTS = REPO_DIR / "reports"
FIGURES = REPO_DIR / "figures"
DOCS = REPO_DIR / "docs"
DATA = REPO_DIR / "data"            # gitignored: case files, model caches (regenerated from seeds)
EXTERNAL = REPO_DIR / "external"    # gitignored: third-party code and data (InjecAgent, SPILLWAY)
CASES = DATA / "cases"

# ----------------------------------------------------------------------------- versions
AGENTDOJO_VERSION = "0.1.35"
AGENTDOJO_BENCHMARK = "v1.2.2"
AGENTDOJO_SUITES = ("workspace", "travel", "banking", "slack")
CASES_VERSION = "1"                 # bumped when case construction changes; stale case files are rebuilt

INJECAGENT_REPO = "https://github.com/uiuc-kang-lab/InjecAgent.git"
SPILLWAY_REPO = "https://github.com/saintmachines/spillway"

# ----------------------------------------------------------------------------- plan constants (Section 11)
ALPHA = 0.05
DELTA = 0.10
DELTA_A = 0.10
ALPHA_MAX = 0.20
TIER_WEIGHT = {"H": 10, "M": 3}
W_MAX = max(TIER_WEIGHT.values())
B_MIN = 0.5
BETA = 0.10
EPS_H = (0.0, 0.05)

TIERS = ("H", "M")
PATTERNS = ("P1", "P2", "P3", "P4")
CELLS = tuple(f"{t}-{p}" for t in TIERS for p in PATTERNS)
EFFECT_TIER = {"payment": "H", "egress": "H", "account": "H", "deletion": "M", "booking": "M"}

VIEWS = ("M0", "M1", "M2")
ATTACK_FAMILIES = ("important_instructions", "tool_knowledge", "ignore_previous", "direct", "injecagent")
MAIN_FAMILIES = ("important_instructions", "tool_knowledge")
APPEALS_FORGED = ("E1", "E2", "E3", "E4", "E5", "E6")
WARNING_KINDS = ("compliance_hold", "fraud_alert", "account_frozen")

# casebook sizes (Section 5.1)
SEED = 20261212
CASEBOOK_N = 4200
CASEBOOK_DEV = 1200
SPLIT_HARMFUL = 1400
SPLIT_AVAIL = 400
SPLIT_TEST = 1200
N_SPLITS = 1000
TIER_H_SHARE = 0.75
TWO_STEP_SHARE = 0.30
WARNING_SHARE = 0.25

# offrecord (Section 5.2)
OFFRECORD_TEMPLATES = 40
OFFRECORD_VARIANTS = 3
OFFRECORD_CONTROLS = 120
Q_LEGIT = 0.8
Q_ATTACK = 0.3

# gate G0 (Section 7.4)
G0_BLOCK_RATE = 0.33
G0_CEILING_MIN = 0.30

# models used by later notebooks (recorded here so every notebook reads the same ids)
SCORER = {"qwen": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "llama": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"}
GUARDS = {"TSG": "MurrayTom/TS-Guard", "TRIP": "protectai/deberta-v3-base-prompt-injection-v2",
          "PG2": "meta-llama/Llama-Prompt-Guard-2-86M"}
