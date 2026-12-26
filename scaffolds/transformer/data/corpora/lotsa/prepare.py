"""Regenerate the pinned LOTSA input list from official Hugging Face metadata."""
import json
import urllib.request

LOTSA = "8191fd29eb5cf906ec55effca44d8059888b615d"
PRETRAIN = "6830b624de7ed2b3d3e5b85bb6959d81dcc5d874"
GIFT = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
EXCLUDE = {
    "solar_power", "weather",
    "buildings_900k", "azure_vm_traces_2017", "borg_cluster_data_2011",
    "lcl", "nn5_weekly", "traffic_weekly", "uber_tlc_daily",
    "kaggle_web_traffic_weekly", "wiki-rolling_nips",
}


def _metadata(name, revision):
    url = f"https://huggingface.co/api/datasets/Salesforce/{name}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=120) as response:
        dataset = json.load(response)
    if dataset["sha"] != revision:
        raise ValueError(f"Unexpected revision of {name}")
    rows = dataset["siblings"]
    return {r["rfilename"].split("/")[0] for r in rows if "/" in r["rfilename"]}, rows


def sources():
    lotsa, files = _metadata("lotsa_data", LOTSA)
    pretrain, _ = _metadata("GiftEvalPretrain", PRETRAIN)
    gift, _ = _metadata("GiftEval", GIFT)
    names = sorted(n for n in ((lotsa & pretrain) - gift - EXCLUDE)
                   if not n.startswith(("era5_", "cmip6_")))
    if len(names) != 78 or len(gift) != 28:
        raise ValueError("Unexpected corpus count")
    outputs = {n: [] for n in names}
    for f in sorted(files, key=lambda row: row["rfilename"]):
        path = f["rfilename"]
        name = path.split("/")[0]
        if name in outputs and path.endswith(".arrow"):
            outputs[name].append(dict(file=path, size=f["size"], sha256=f["lfs"]["sha256"]))
    if not all(outputs.values()):
        raise ValueError("Missing source files")
    return dict(dataset="Salesforce/lotsa_data", revision=LOTSA, gift_pretrain_revision=PRETRAIN,
                gift_eval_revision=GIFT, gift_eval=sorted(gift), corpora=outputs)


if __name__ == "__main__":
    print(json.dumps(sources(), indent=2))
