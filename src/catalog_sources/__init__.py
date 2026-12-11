"""Dataset adapters for the request catalog (catalog.py). One module per dataset, same interface:

  load(root) -> list of raw records
  build(record, rng) -> dict(messages, image_path, reference, source_id, group_id, turn) or None to skip
  score(answer, reference) -> float in [0, 1], or None if the dataset has no automatic score

`workload` is the RUNS modality the adapter's requests belong to. To add or swap a dataset, add a
module here, register it in SOURCES, and add its run ids to macro_core.MACRO_RUNS (see docs/macrobenchmark-plan.md).
"""
from catalog_sources import coqa, sharegpt, vqav2

SOURCES = {"vqav2": vqav2, "coqa": coqa, "sharegpt": sharegpt}
