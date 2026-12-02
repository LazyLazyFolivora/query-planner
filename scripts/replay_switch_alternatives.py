"""Execute a small, auditable set of alternative actions at switch states.

Run with retrieval-data-factory's Python environment. No model or future-plan
fields are used to construct candidate arguments.
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


# Case IDs refer to the fixed visible-review packet. Arguments are drawn from
# the question and previously observed entity references / PMID metadata.
GRAPH_BRANCHES = {
    2: [("neighbors", {"entity": "IL6", "relation": "bioprocess_protein", "limit": 100}),
        ("neighbors", {"entity": "IL6R", "relation": "bioprocess_protein", "limit": 100}),
        ("neighbors", {"entity": "JAK1", "relation": "bioprocess_protein", "limit": 100})],
    7: [("neighbors", {"entity": "CHD8", "relation": "protein_protein", "limit": 100}),
        ("neighbors", {"entity": "SCN2A", "relation": "protein_protein", "limit": 100})],
    13: [("neighbors", {"entity": "Tacrolimus", "relation": "drug_protein", "limit": 100}),
         ("neighbors", {"entity": "Sirolimus", "relation": "drug_protein", "limit": 100})],
    14: [("relations", {"entity": "CFTR", "target": "SLC26A9"}),
         ("relations", {"entity": "CFTR", "target": "NEDD4"})],
    16: [("relations", {"entity": "IL6", "target": "IL6R"})],
    18: [("relations", {"entity": "IL6", "target": "IL6R"}),
         ("relations", {"entity": "IL6R", "target": "JAK1"})],
    21: [("relations", {"entity": "EDN1", "target": "EDNRA"}),
         ("relations", {"entity": "EDN1", "target": "EDNRB"})],
    22: [("relations", {"entity": "CFTR", "target": "SLC26A9"}),
         ("relations", {"entity": "CFTR", "target": "SCNN1B"})],
    27: [("neighbors", {"entity": "primekg:disease:4496", "relation": "disease_protein", "limit": 100})],
    29: [("neighbors", {"entity": "Infliximab", "relation": "drug_protein", "limit": 100})],
}
PUBMED_BRANCHES = {1: "38393328", 17: "27936479", 23: "10598085"}
CASE_SAMPLE_IDS = {
    1: "sample_f3431d3506d17f4c50aae9f1", 2: "sample_28dcdf60c9c05a3021762576",
    7: "sample_5deb1354c5f3e84261904abd", 13: "sample_7bae8d4bb2decd7a980c4c90",
    14: "sample_1a7041b485e86632939ed66c", 16: "sample_da6c9ddee3df2337878668d4",
    17: "sample_06b50ecd0b8ec318d86d6d6c", 18: "sample_cfb6ef36fcc701de2a5e464b",
    21: "sample_6d2ac258756a1223b717c655", 22: "sample_356dc5789ceea2c9c01ddec3",
    23: "sample_b10094da5af24b00f6dbb49c", 27: "sample_c4580fc50c6645f3f028d8fc",
    29: "sample_e1684cf3995c317f5ff3eb79",
}


class MemoryStore:
    def put(self, _value):
        return "transient-unpersisted"

    def pace_request(self, _host, _interval):
        return 0


def prior_observations(visible, raw):
    observations = {item["step_id"]: item for item in raw["observations"]}
    return [observations[item["step_id"]] for item in visible["history"]]


def known_before(visible, raw, text):
    """A replay argument must be present in the question or prior returns."""
    if text.casefold() in raw["question"].casefold():
        return True
    for item in prior_observations(visible, raw):
        if text.casefold() in json.dumps(item.get("observation", {}), ensure_ascii=False).casefold():
            return True
    return False


def graph_witnesses(result):
    return [{"record_id": item["record_id"], "relation": item["relation"],
             "head": item["head"]["name"], "tail": item["tail"]["name"],
             "source": item.get("source")}
            for item in result.get("records", [])]


async def replay(packet, raw_samples, factory_root):
    sys.path.insert(0, str(factory_root / "backend"))
    import httpx
    from factory.settings import load_settings
    from factory.sources.base import Transport
    from factory.sources.external import pubmed
    from factory.sources.graph import GraphSource

    settings = load_settings()
    graph_stat = Path(settings.sources["primekg"].path).stat()
    graph = GraphSource(settings.sources["primekg"].path,
                        str(settings.sources["primekg"].extra.get("entity_catalog", "")))
    outputs = []
    async with httpx.AsyncClient(proxy=settings.source_proxy or None, trust_env=False) as client:
        for number, sample in enumerate(packet, 1):
            if number not in GRAPH_BRANCHES and number not in PUBMED_BRANCHES:
                continue
            result = {"case": number, "sample_id": sample["sample_id"],
                      "group_id": sample["group_id"], "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                      "source_versions": {"primekg_size": graph_stat.st_size,
                                          "primekg_modified_ns": graph_stat.st_mtime_ns,
                                          "pubmed_endpoint": settings.sources["pubmed"].base_url},
                      "branches": []}
            raw = raw_samples[sample["sample_id"]]
            for operation, args in GRAPH_BRANCHES.get(number, []):
                for key in ("entity", "target"):
                    if key in args and not known_before(sample, raw, args[key]):
                        raise ValueError(f"Case {number}: {key} was unavailable before the branch")
                observed = await asyncio.to_thread(graph.execute, operation, args)
                result["branches"].append({
                    "candidate_action": "graph." + operation + "|primekg", "semantic_args": args,
                    "status": "succeeded", "record_count": len(observed.get("records", [])),
                    "has_more": observed.get("has_more", False),
                    "witnesses": graph_witnesses(observed),
                })
            if number in PUBMED_BRANCHES:
                pmid = PUBMED_BRANCHES[number]
                if not known_before(sample, raw, pmid):
                    raise ValueError(f"Case {number}: PMID was unavailable before the branch")
                transport = Transport(client, MemoryStore(), None, f"pilot-{number}")
                observed = await pubmed("read", {"id": pmid}, settings.sources["pubmed"], transport)
                result["branches"].append({
                    "candidate_action": "external.documents.read|pubmed", "semantic_args": {"id": pmid},
                    "status": "succeeded", "records": observed.get("records", []),
                    "coverage": observed.get("coverage"),
                })
            outputs.append(result)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", type=Path, required=True)
    parser.add_argument("--factory-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "retrieval-data-factory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packet = [json.loads(line) for line in args.packet.open(encoding="utf-8")]
    if len(packet) != 30 or len({item["group_id"] for item in packet}) != 30:
        parser.error("Expected the fixed 30-group visible pilot packet")
    if any(packet[number - 1]["sample_id"] != sample_id for number, sample_id in CASE_SAMPLE_IDS.items()):
        parser.error("Pilot packet order or sample IDs changed; do not replay arguments against another question")
    wanted = {item["sample_id"] for item in packet}
    raw_samples = {}
    for path in args.datasets:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                item = json.loads(line)
                if item["sample_id"] in wanted:
                    raw_samples.setdefault(item["sample_id"], item)
    if set(raw_samples) != wanted:
        parser.error("Missing original samples for the visible pilot packet")
    outputs = asyncio.run(replay(packet, raw_samples, args.factory_root.resolve()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs),
                           encoding="utf-8")
    print(json.dumps({"cases": len(outputs), "branches": sum(len(row["branches"]) for row in outputs),
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
