"""Write PDL-style results_nonzero.json beside each hybrid results.json."""

import json
from pathlib import Path


FIELDS = (
    "sample", "state_sample", "action_sample", "queues",
    "difference", "reason", "steps", "elapsed",
)
PARAMETERS = (
    "policy_dir", "indices", "stationary_length", "transient",
    "sample_number", "sample_action_number", "cpus", "seed", "max_steps",
)


def convert(directory: Path) -> None:
    with (directory / "results.json").open(encoding="utf-8") as source:
        data = json.load(source)

    result = {
        "parameters": {key: data["parameters"][key] for key in PARAMETERS},
        "workers": data["workers"],
        "cache": data["cache"],
        "records": [],
    }
    for record in data["records"]:
        if record["difference"] in (None, 0):
            continue
        row = {key: record[key] for key in FIELDS}
        row["trace"] = record.get("trace") or f"sample_{record['sample']:06d}.json"
        result["records"].append(row)

    # Keep the original run statistics, including samples omitted above.
    for key in ("attempted", "same_action", "discarded", "sum", "winner", "complete"):
        result[key] = data[key]

    output = directory / "results_nonzero.json"
    with output.open("w", encoding="utf-8") as target:
        json.dump(result, target, separators=(",", ":"))
    print(f"{output}: {len(result['records'])} nonzero records")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    convert(base / "000020_vs_000030")
