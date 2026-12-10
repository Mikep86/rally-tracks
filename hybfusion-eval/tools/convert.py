"""
Converts one hybfusion dataset from gs://elastic-ml-hybfusion/data/<dataset>/ into the text files of a hybfusion-eval bundle:

* documents.json.zst: {"row", "docid", <every string column except doc_id, text and text_all>}, in corpus.parquet order
* queries.json.bz2: {"query_id", "text", "row"} of the eval split's queries that have qrels; row is the position in queries.parquet
* qrels.tsv: query_id, doc_id, grade, 0

Embeddings are not converted: the track reads the bucket's emb/<dataset>/<model>/*.npy files as they are. The registry entry
for registry.j2 is printed at the end.

Rally imports every module of the track directory, including this one, so pyarrow is only imported where it is used.

Usage (pyarrow and the gcloud and zstd CLIs are required):
    python tools/convert.py SciFact --out /path/to/bundles
"""

import argparse
import bz2
import json
import os
import subprocess
import sys

BUCKET = "gs://elastic-ml-hybfusion"
# Concatenations of the other fields; indexing them would count the same words twice
DERIVED_COLUMNS = {"text", "text_all"}


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def fetch_parquet(dataset, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    for name in ("corpus", "queries", "qrels"):
        if not os.path.exists(os.path.join(cache_dir, f"{name}.parquet")):
            run("gcloud", "storage", "cp", f"{BUCKET}/data/{dataset}/{name}.parquet", cache_dir)


def available_models(dataset):
    listing = run("gcloud", "storage", "ls", f"{BUCKET}/emb/{dataset}/")
    return sorted(line.rstrip("/").rsplit("/", 1)[-1] for line in listing.split() if line.endswith("/"))


def write_documents(corpus_file, out_dir):
    import pyarrow.parquet as pq

    corpus = pq.read_table(corpus_file)
    candidates = [
        f.name for f in corpus.schema if f.name != "doc_id" and f.name not in DERIVED_COLUMNS and str(f.type) in ("string", "large_string")
    ]
    columns = {name: corpus.column(name).to_pylist() for name in candidates}
    fields = [name for name in candidates if any(v for v in columns[name])]
    doc_ids = corpus.column("doc_id").to_pylist()
    json_path = os.path.join(out_dir, "documents.json")
    with open(json_path, "w", encoding="utf-8") as out:
        for row, doc_id in enumerate(doc_ids):
            doc = {"row": row, "docid": str(doc_id)}
            for name in fields:
                value = columns[name][row]
                if value:
                    doc[name] = value
            out.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
            out.write("\n")
    uncompressed_bytes = os.path.getsize(json_path)
    run("zstd", "-q", "-f", "-T0", "--rm", json_path, "-o", json_path + ".zst")
    return {
        "fields": fields,
        "document-count": len(doc_ids),
        "compressed-bytes": os.path.getsize(json_path + ".zst"),
        "uncompressed-bytes": uncompressed_bytes,
    }


def write_queries_and_qrels(queries_file, qrels_file, split, out_dir):
    import pyarrow.parquet as pq

    qrels = pq.read_table(qrels_file).to_pylist()
    qrels = [q for q in qrels if q["split"] == split]
    judged = {q["query_id"] for q in qrels}
    queries = pq.read_table(queries_file, columns=["query_id", "text", "split"]).to_pylist()
    written = 0
    with bz2.open(os.path.join(out_dir, "queries.json.bz2"), "wt", encoding="utf-8") as out:
        for row, query in enumerate(queries):
            if query["split"] == split and query["query_id"] in judged:
                out.write(json.dumps({"query_id": query["query_id"], "text": query["text"], "row": row}, ensure_ascii=False))
                out.write("\n")
                written += 1
    with open(os.path.join(out_dir, "qrels.tsv"), "w", encoding="utf-8") as out:
        for q in qrels:
            # TREC-COVID has a few -1 judgments; nDCG treats them as not relevant
            out.write(f"{q['query_id']}\t{q['doc_id']}\t{max(int(q['grade']), 0)}\t0\n")
    return written, len(qrels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--out", required=True, help="Bundles are written to <out>/hybfusion-<dataset>/")
    parser.add_argument("--split", default="test", help="Split whose queries and qrels are evaluated (default: test)")
    parser.add_argument("--cache", help="Where the parquet files are downloaded to (default: <out>/parquet/<dataset>)")
    args = parser.parse_args()

    cache_dir = args.cache or os.path.join(args.out, "parquet", args.dataset)
    out_dir = os.path.join(args.out, f"hybfusion-{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    fetch_parquet(args.dataset, cache_dir)
    documents = write_documents(os.path.join(cache_dir, "corpus.parquet"), out_dir)
    n_queries, n_qrels = write_queries_and_qrels(
        os.path.join(cache_dir, "queries.parquet"), os.path.join(cache_dir, "qrels.parquet"), args.split, out_dir
    )
    if n_queries == 0:
        sys.exit(f"No [{args.split}] queries with qrels in [{args.dataset}]")
    fields = documents.pop("fields")
    entry = {
        "fields": fields,
        "lexical_fields": fields,
        "eval_split": args.split,
        "queries": n_queries,
        "qrels": n_qrels,
        "models": available_models(args.dataset),
        "documents": documents,
    }
    print(f"Wrote [{out_dir}]", file=sys.stderr)
    print(f"{json.dumps(args.dataset)}: {json.dumps(entry)},")


if __name__ == "__main__":
    main()
