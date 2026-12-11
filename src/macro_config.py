"""Every switchable macrobenchmark decision, in one place (docs/macrobenchmark-design.md lists the reasons).

Scripts import these constants; their command-line flags override them. Change a value here,
not in the scripts. Changing a catalog value (sources, templates, filters, boundaries, pools, seed)
means rebuilding the catalog and reprofiling; see docs/macrobenchmark-plan.md.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- data sources (D1)
DATA_ROOT = Path("dataset")
CATALOG_DIR = DATA_ROOT / "catalog"
CATALOG_FILE = CATALOG_DIR / "catalog.jsonl"
CATALOG_META = CATALOG_DIR / "catalog_meta.json"
COCO_IMAGES = DATA_ROOT / "coco" / "val2017"     # the Phase 1/2 images; VQA uses the same photos
CNN_DAILYMAIL_DIR = DATA_ROOT / "cnn_dailymail"  # Phase 1 articles for run 03 (S2 mix)

VQAV2_DIR = DATA_ROOT / "vqav2"                   # https://visualqa.org/download.html (val2014 files)
VQAV2_QUESTIONS = "v2_OpenEnded_mscoco_val2014_questions.json"
VQAV2_ANNOTATIONS = "v2_mscoco_val2014_annotations.json"
VQAV2_URLS = ("https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip",
              "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip")

COQA_DIR = DATA_ROOT / "coqa"                     # HF stanfordnlp/coqa, parquet files
COQA_HF_ID = "stanfordnlp/coqa"
COQA_REVISION = "0d9e9952f1ef6e5415492d3d84b5873259137e3c"
COQA_SPLITS = ("validation", "train")             # train is used only if validation runs short

SHAREGPT_DIR = DATA_ROOT / "sharegpt"
SHAREGPT_HF_ID = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
SHAREGPT_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_LANGUAGE = "en"                          # langdetect code of the chosen user turn

TOKENIZER_HF_ID = "Qwen/Qwen2.5-Omni-3B"          # tokenizer + image processor settings
TOKENIZER_REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
TOKENIZER_DIR = DATA_ROOT / "tokenizer" / "Qwen2.5-Omni-3B"
SYSTEM_PROMPT = "You are a helpful assistant."    # the model's chat template default (llama-server)
# llama-server (mtmd) counts this many tokens per image beyond the image processor's grid;
# measured on the Phase 1 COCO requests (runs 04-06, 6 of 6 exact), see tests/test_tokens_catalog.py.
IMAGE_EXTRA_TOKENS = 10

# ---------------------------------------------------------------- request formats (D2)
VQA_TEMPLATE = "{question}\nAnswer the question using a single word or phrase."
COQA_INSTRUCTION = "Read the story and answer each question briefly."
COQA_TEMPLATE = "{instruction}\n\nStory:\n{story}\n\n{question}"

# ---------------------------------------------------------------- catalog (D3, D4, D6)
CATALOG_SEED = 291
MAX_PROMPT_TOKENS = 3584          # 4,096-token slot minus room for a 512-token answer later
SHAREGPT_BOUNDS = (256, 1024)     # s < 256 <= m < 1024 <= l <= MAX_PROMPT_TOKENS (prompt incl. template)
# The built catalog (dataset/catalog) still stores the old run ids 09-13; catalog.load_catalog and
# load_meta map them on read, so the catalog file and its lock stay byte-identical.
CATALOG_RUN_IDS = {"09": "20", "10": "21", "11": "22", "12": "23", "13": "24"}
SHAREGPT_CLASS_RUN = {"s": "22", "m": "23", "l": "24"}
PROFILE_POOL = 50                 # profiling requests per class (1 warm-up + up to 49 measured)
TRACE_POOL_CAP = 1500             # trace requests kept per class
SEED_BLOCKS = 3                   # disjoint trace-pool blocks, one per evaluation seed
# Reused Phase 1 runs in macro traces: seed s uses inputs from REUSED_INPUT_BLOCK * s upward,
# never the profiled inputs (0..PROFILE_POOL) and never another seed's block.
REUSED_INPUT_BLOCK = 1000
REUSED_RUNS = ("03", "05", "06")
# Where each reused run's inputs sit inside its seed block (offsets from REUSED_INPUT_BLOCK * seed):
# 05 and 06 draw on the same COCO image list, so they get separate ranges and never share a photo.
REUSED_RANGES = {"03": (0, 1000), "05": (0, 400), "06": (400, 1000)}
# Capacity guess (req/s) used only to check that the seed blocks are big enough before profiling;
# the macro mix's real capacity is ~0.2 req/s (recomputed after profiling).
CAPACITY_GUESS = 0.25

# ---------------------------------------------------------------- mixes (D7, D11)
# Natural shares of ShareGPT s/m/l in the filtered population, from `catalog.py stats`
# (copied here after every catalog build; tracegen never reads the catalog at import).
SHAREGPT_SHARES = {"22": 0.4475, "23": 0.3128, "24": 0.2397}   # measured by `catalog.py stats` on catalog 9562005389c6 (results/macro/catalog.lock.json)


def _family_mix(image_share: float) -> dict[str, float]:
    """Run-id weights (percent) for a given image share; within-family ratios are fixed (D7)."""
    text = 100 - image_share
    mix = {"20": image_share * 2 / 3, "05": image_share / 6, "06": image_share / 6, "21": text / 2}
    for run, share in SHAREGPT_SHARES.items():
        mix[run] = text / 2 * share
    return mix


def _long_mix() -> dict[str, float]:
    """S2: ShareGPT-l, CNN/DM 3,072 and image-4 at 10% each; the other 70% is macro without 06 and 24."""
    base = {r: w for r, w in _family_mix(50).items() if r not in ("06", "24")}
    total = sum(base.values())
    mix = {r: 70 * w / total for r, w in base.items()}
    mix.update({"24": 10.0, "03": 10.0, "06": 10.0})
    return mix


def mix_string(mix: dict[str, float]) -> str:
    """{'20': 33.3, ...} -> '20=33.3333,...' for tracegen --mix."""
    return ",".join(f"{run}={weight:.4f}" for run, weight in sorted(mix.items()) if weight > 0)


def macro_mixes() -> dict[str, str]:
    """tracegen MIXES entries of the macrobenchmark."""
    return {"macro": mix_string(_family_mix(50)),
            "macro-text-heavy": mix_string(_family_mix(30)),
            "macro-image-heavy": mix_string(_family_mix(70)),
            "macro-long": mix_string(_long_mix())}

# ---------------------------------------------------------------- deadlines (D10)
SLO_MACRO = "20=4,05=4,06=4,21=4,22=3,23=3,24=4,03=4"   # x fastest solo time; TTFT uses the same
NO_TPOT_RUNS = ("20", "21")       # answers mostly < 4 tokens: no TPOT target
MIN_TPOT_TOKENS = 4               # analysis checks TPOT only on answers at least this long
RESCORE_FACTORS = (2, 3, 4, 5, 6) # deadline re-scoring of commit-on-arrival policies
# Phase 2 deadline factors by original modality (bridge traces keep them).
BRIDGE_SLO = {"chat": 3, "text": 4, "image": 4, "audio": 4}
BRIDGE_MAP = "00=22,01=21,02=23,03=24,04=20"   # Phase 2 run -> macro run (05-08 unchanged)
BRIDGE_TRACES = {"poisson-load0.6-s1": ("rr", "least", "ect"),
                 "poisson-load1.0-s1": ("rr", "least", "ect"),
                 "onoff-load0.7-s1": ("ect", "least")}

# ---------------------------------------------------------------- traffic and runs (D8, D9)
DURATION_S = 900                  # 15-minute arrival windows (open team question 4: 1800)
SEEDS = (1, 2, 3)
LIVE_LOADS = (0.6, 0.8, 1.0)      # re-set after the Tier 0 pilot
SIM_LOADS = (0.4, 0.6, 0.8, 1.0, 1.2, 1.4)
TOKEN_LOAD = 0.8                  # tier 1 runs ect-token at this load; must be one of the tier's loads
ONOFF_LOADS = (0.8, 1.0)          # tier 2 S1 on/off (bursty stress) loads
S2_LOAD = 0.8                     # tier 2 S2 long-context load
ONOFF = dict(burst_factor=3.0, burst_fraction=0.2, burst_length=60.0)   # Phase 2's setting
OVERLOAD = dict(base_load=0.6, step_at=60, step_length=300, knee_multiple=1.3,
                timeout_s=600, max_drain_s=900, seeds=(1,))   # one bounded run per policy (decision 20)
TIER_POLICIES = {"tier1": ("rr", "least", "ect"), "tier1-token": ("ect-token",),
                 "tier2": ("rr", "least", "ect")}
SIM_POLICIES = ("random", "rr", "least", "ect", "ect-token", "slo")

# ---------------------------------------------------------------- statistics (D10)
CLASS_FLOOR = 100                 # requests per class per configuration, pooled over seeds
LONG_CLASS_FLOOR = 30             # ShareGPT-l (natural share; precise numbers come from S2)
BOOTSTRAP_BLOCK_S = 60            # CI resampling block (contiguous arrival window, within a seed)
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 291
TRIM_S = 60                       # analysis window trims at each end (as in Phase 2)
SIM_CHECK_P95_TOL = 0.30          # sim cross-check: each policy's sim p95 within 30% of live (plan: 20-30%)

# ---------------------------------------------------------------- paths
MACRO_OUT = Path("results/macro")
SMOKE_OUT = Path("results/macro-smoke")   # smoke tests (--requests N) never share a folder with real runs
NODES_MACRO = MACRO_OUT / "nodes-macro.json"
NODES_BRIDGE = MACRO_OUT / "nodes-bridge.json"
NODES_AMX = MACRO_OUT / "nodes-amx.json"
# (scenario, arrivals, load, seed): traces/macro/team-<arrivals>-load<load>-s<seed>.csv. Order matters:
# plan_jobs lists every load-1.0 job before any load-1.4 job.
TEAM_TRACES = [("s1", "azure", 1.0, 1), ("s1", "azure", 1.4, 1)]
# Run order = priority; stage-split goes last because it saves and restores slots.
TEAM_POLICIES_LIVE = ("ect", "stage", "stage-tpot", "stage-prefix", "stage-both", "stage-split")
TEAM_EXTRA_ARGS = {p: ["--runner", "team"] + (["--split-transport", "direct"] if p == "stage-split" else [])
                   for p in TEAM_POLICIES_LIVE}
TEAM_MAX_DRAIN_S = 1200           # main.py run --max-drain-s (the team default), passed on conversation traces
# main.py enforces --max-drain-s only in replay_adaptive (the stage policies); least/ect wait for every request.
TEAM_DRAIN_POLICIES = ("stage", "stage-tpot", "stage-prefix", "stage-both", "stage-split")
TEAM_OUT = Path("results/macro-team-mixed")
REF_RUNS = {
    "ect": ("20261204T012603Z",),
    "stage": ("20261205T023842Z", "20261205T230146Z"),
    "stage-split": ("20261205T025537Z", "20261205T224345Z"),
}
MACRO_TRACES = Path("traces/macro")
OUTPUT_CAP = 128                  # benchmark.OUTPUT_TOKENS (recorded with every run)

# ---------------------------------------------------------------- conversations (FINAL_CHANGES.md 6-7)
DIALOGUE_DIR = DATA_ROOT / "reuse-coqa"
DIALOGUE_MANIFEST = DIALOGUE_DIR / "manifest.jsonl"
DIALOGUE_STORIES = 20             # traces need ~12 (load 1.0) / ~16 (1.4); the rest is margin for the pilot
DIALOGUE_SEED = CATALOG_SEED
DIALOGUE_MAX_PROMPT_TOKENS = 1500 # turn-3 prompt (story + 3 questions + 2 gold answers)
DIALOGUE_MANIFEST_SHA256 = "895e2ffc77013e5e2b85bd198c92332083fa19310a3dc2434111a2bc12597d28"  # macro_dialogues.py build (deterministic; dataset/ is not in git)
PILOT_OUT = TEAM_OUT / "pilot"    # macro_pilot.py: <node>/ per node, merged pilot.csv + capabilities.json
TEAM_SESSIONS = 5
TEAM_DATASETS = ("coqa", "visdial", "audio-dialogues")
TEAM_TRACE_PREFIX = "team-mixed-azure"
TEAM_REUSE_PROFILE = PILOT_OUT / "pilot.csv"
TEAM_MANIFEST_DIR = DATA_ROOT / "reuse-macro-mixed"

# ---------------------------------------------------------------- Azure arrivals (FINAL_CHANGES.md 8)
AZURE_DIR = DATA_ROOT / "azure"
AZURE_2023 = {"file": "AzureLLMInferenceTrace_conv.csv",   # 2023 Conversation stream, CC-BY-4.0
              "url": "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
                     "AzureLLMInferenceTrace_conv.csv",
              "sha256": "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"}
AZURE_SECONDS = AZURE_DIR / "azure2023-conv-seconds.csv"   # macro_azure.py convert
AZURE_SECONDS_SHA256 = "25aaeb0538828b3ed350e8c60e002133a0179c20aff8090b0cc44a55cfef1edd"
AZURE_OFFSET = 200                # Preble's offset into the trace
