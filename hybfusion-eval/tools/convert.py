"""
Converts one hybfusion dataset from gs://elastic-ml-hybfusion/data/<dataset>/ into the text files of a hybfusion-eval bundle:

* documents.json.zst: {"row", "docid", <every string column except doc_id, text and text_all>}, in corpus.parquet order
* queries.json.bz2: {"query_id", "text", "row"} of the eval split's queries that have qrels; row is the position in queries.parquet
* qrels.tsv: query_id, doc_id, grade, 0

Embeddings are not converted: the track reads the bucket's emb/<dataset>/<model>/*.npy files as they are. The registry entry
for registry.j2 is printed at the end.

When a concatenated variant of the dataset exists (a data/<variant>/manifest.json with derived_from set to the dataset, whose
text is the source's text_all), the entry gets text_all_fields, the fields that text_all joins (found from the corpus and checked
on every document), and text_all in field_vectors for each model with vectors of the variant.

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
    """The models with vectors of text, and per model the fields with their own vectors (<model>.<field>/)."""
    names = sorted(line.rstrip("/").rsplit("/", 1)[-1] for line in listing.split() if line.endswith("/"))
    field_vectors = {}
    for name in names:
        if "." in name:
            model, field = name.split(".", 1)
            field_vectors.setdefault(model, []).append(field)
    return [name for name in names if "." not in name], field_vectors


def concatenated_variant(dataset):
    """The dataset's concatenated variant, the data/<variant>/ whose manifest has derived_from set to it, or None."""
    manifests = run("gcloud", "storage", "cat", f"{BUCKET}/data/*/manifest.json")
    decoder, pos, variants = json.JSONDecoder(), 0, []
    while pos < len(manifests):
        if manifests[pos].isspace():
            pos += 1
            continue
        manifest, pos = decoder.raw_decode(manifests, pos)
        if manifest.get("derived_from") == dataset:
            variants.append(manifest["dataset"])
    if len(variants) > 1:
        sys.exit(f"Several variants derive from [{dataset}]: {variants}")
    return variants[0] if variants else None


def text_all_fields(corpus_file, fields):
    """
    The fields that the corpus's text_all joins, in order. text_all is each non-empty field as "<field>: <value>", one per line,
    so a field is in it if its line appears in any document; the join of those fields must then equal text_all in every document.
    """
    import pyarrow.parquet as pq

    corpus = pq.ParquetFile(corpus_file)
    joined = []
    for batch in corpus.iter_batches(columns=[*fields, "text_all"]):
        columns = {name: batch.column(name).to_pylist() for name in [*fields, "text_all"]}
        for i in range(batch.num_rows):
            text_all = columns["text_all"][i] or ""
            for name in fields:
                value = columns[name][i]
                if name not in joined and value and f"{name}: {value}" in text_all:
                    joined.append(name)
    joined = [name for name in fields if name in joined]
    row = 0
    for batch in corpus.iter_batches(columns=[*joined, "text_all"]):
        columns = {name: batch.column(name).to_pylist() for name in [*joined, "text_all"]}
        for i in range(batch.num_rows):
            expected = "\n".join(f"{name}: {columns[name][i]}" for name in joined if columns[name][i])
            if expected != (columns["text_all"][i] or ""):
                sys.exit(f"text_all of row [{row}] is not the labelled join of {joined}")
            row += 1
    return joined


def write_documents(corpus_file, out_dir):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    # Read in batches: the larger corpora (STaRK) do not fit in memory as Python objects
    corpus = pq.ParquetFile(corpus_file)
    schema = corpus.schema_arrow
    candidates = [
        f.name for f in schema if f.name != "doc_id" and f.name not in DERIVED_COLUMNS and str(f.type) in ("string", "large_string")
    ]
    fields = set()
    for batch in corpus.iter_batches(columns=candidates):
        for name in candidates:
            if name not in fields and pc.any(pc.greater(pc.utf8_length(batch.column(name)), 0)).as_py():
                fields.add(name)
    fields = [name for name in candidates if name in fields]
    json_path = os.path.join(out_dir, "documents.json")
    row = 0
    with open(json_path, "w", encoding="utf-8") as out:
        for batch in corpus.iter_batches(columns=["doc_id", *fields]):
            columns = {name: batch.column(name).to_pylist() for name in ["doc_id", *fields]}
            for i in range(batch.num_rows):
                doc = {"row": row, "docid": str(columns["doc_id"][i])}
                for name in fields:
                    value = columns[name][i]
                    if value:
                        doc[name] = value
                out.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
                out.write("\n")
                row += 1
    uncompressed_bytes = os.path.getsize(json_path)
    run("zstd", "-q", "-f", "-T0", "--rm", json_path, "-o", json_path + ".zst")
    return {
        "fields": fields,
        "document-count": row,
        "compressed-bytes": os.path.getsize(json_path + ".zst"),
        "uncompressed-bytes": uncompressed_bytes,
    }


def write_queries_and_qrels(queries_file, qrels_file, split, out_dir):
    import pyarrow.parquet as pq

    queries = pq.read_table(queries_file, columns=["query_id", "text", "split"]).to_pylist()
    # A blank query can't be evaluated: Elasticsearch rejects it (the rrf retriever with "[query] cannot be empty"). ToolRet has one.
    blank = sorted(q["query_id"] for q in queries if q["split"] == split and not (q["text"] or "").strip())
    if blank:
        print(f"Dropped [{len(blank)}] blank queries: {blank}", file=sys.stderr)
    blank = set(blank)
    qrels = pq.read_table(qrels_file).to_pylist()
    qrels = [q for q in qrels if q["split"] == split and q["query_id"] not in blank]
    judged = {q["query_id"] for q in qrels}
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
    models, field_vectors = available_models(args.dataset)
    entry = {
        "fields": fields,
        "lexical_fields": fields,
        "eval_split": args.split,
        "queries": n_queries,
        "qrels": n_qrels,
        "models": models,
        "documents": documents,
        "field_vectors": field_vectors,
    }
    variant = concatenated_variant(args.dataset)
    if variant is not None:
        entry["text_all_fields"] = text_all_fields(os.path.join(cache_dir, "corpus.parquet"), fields)
        # The variant's vectors embed text_all, so they are the text_all field's vectors
        for model in available_models(variant)[0]:
            field_vectors.setdefault(model, []).append("text_all")
    print(f"Wrote [{out_dir}]", file=sys.stderr)
    print(f"{json.dumps(args.dataset)}: {json.dumps(entry)},")


if __name__ == "__main__":
    main()
