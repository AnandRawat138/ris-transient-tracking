"""Build the processed full-wave dataset, quality report, statistics and data dictionary.

Inputs : data/simulation/openems/runs/*.npz|json   (from run_openems_sweep.py)
Outputs: data/processed/openems_v1.(parquet|csv.gz) + .card.json
         results/metrics/dataset_quality.json, results/tables/dataset_statistics.csv
         documentation/data_dictionary.md
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ris.dataset.build import openems_runs_to_frame, save_processed  # noqa: E402
from ris.dataset.schema import data_dictionary_markdown  # noqa: E402
from ris.dataset.validation import descriptive_statistics, quality_report  # noqa: E402


def main():
    val = json.loads((REPO / "results/metrics/openems_validation.json").read_text())
    # method error floor = worst max |Gamma error| over the analytical validation cases
    floor = max(c["max_abs_err_gamma"] for c in val["cases"].values())
    df = openems_runs_to_frame(REPO / "data/simulation/openems/runs", uncertainty_abs=floor)
    rep = quality_report(df, passivity_tol=0.02)
    rep["uncertainty_floor_from_validation"] = floor
    card = save_processed(df, REPO / "data/processed", "openems_v1",
                          {"generator": "experiments/run_openems_sweep.py", "validation": "results/metrics/openems_validation.json",
                           "solver": val["provenance"]["solver_version"]})
    rep["dataset_card"] = card
    (REPO / "results/metrics/dataset_quality.json").write_text(json.dumps(rep, indent=2, default=str))
    descriptive_statistics(df).to_csv(REPO / "results/tables/dataset_statistics.csv")
    counts = df.groupby(["variant", "polarization", "patch_mm"])["state_id"].nunique().rename("n_states")
    counts.to_csv(REPO / "results/tables/dataset_state_counts.csv")
    (REPO / "documentation/data_dictionary.md").write_text(
        "# Data dictionary\n\nGenerated from `src/ris/dataset/schema.py`.\n\n" + data_dictionary_markdown() + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "dataset_card"}, indent=1, default=str))
    print(counts)


if __name__ == "__main__":
    main()
