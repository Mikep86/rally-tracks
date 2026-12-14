"""
Offline evaluation of fusion methods (level 1): scores fusion functions on the signal cache that the track's dump-signals
operation writes (python tools/local_eval.py <label> --config signals), and prints nDCG@10 per dataset and model.

Each fusion is a Python function of one query's signals and a model, returning a score per candidate (NaN for a candidate it
doesn't retrieve). The built-in ones replicate the track's strategies at size 100, so a new idea is one more function:
write it in a module with a FUSIONS dict and pass --module. The module can "import fusion_lab" for the building blocks
(top_k, knn, linear_text, add, ...).

Usage:
    PYTHONPATH=~/.rally/libs python3 tools/fusion_lab.py [--datasets ...] [--models ...] [--fusions ...]
    PYTHONPATH=~/.rally/libs python3 tools/fusion_lab.py --baseline linear_type --fusions linear_type my_idea --module my_ideas.py
    PYTHONPATH=~/.rally/libs python3 tools/fusion_lab.py --check main-686138-exact --models strong

--baseline adds each fusion's delta to the baseline fusion with a 95% paired bootstrap interval over the queries ("*" when it
excludes 0). --check compares per query with a tools/local_eval.py run of the same Elasticsearch build, to confirm that the
offline replicas match Elasticsearch.

~/.rally/libs holds the numpy and pytrec_eval that Rally installs for the track. Rally imports every module of the track
directory, so numpy is only imported in main.
"""

import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict

SIZE = 100
RRF_RANK_CONSTANT = 60
# LogOddsFusion clamps each clause's probability before taking its logit
PROBABILITY_CLAMP = 1e-7
SIGNALS_DIR = "~/.rally/hybfusion-signals"
DATA_DIR = "~/.rally/benchmarks/data"
RUNS_DIR = os.path.expanduser("~/.rally/hybfusion-local")
BOOTSTRAP_SAMPLES = 1000
# The track's strategy of each built-in fusion, to match tools/local_eval.py results
ES_STRATEGY = {
    "lexical": ("lexical", None),
    "semantic": ("semantic", None),
    "bayesian": ("bayesian", None),
    "linear_type": ("linear_type", None),
    "rrf": ("rrf", 60),
    "linear-minmax": ("linear", "minmax"),
    "linear_dfs": ("linear_dfs", None),
}

np = None


class Query:
    """One query's candidates and signals, plus its dataset's statistics."""

    def __init__(self, dataset, i):
        lo, hi = dataset.offsets[i], dataset.offsets[i + 1]
        self.dataset = dataset
        self.query_id = dataset.query_ids[i]
        self.docids = dataset.docids[dataset.candidates[lo:hi]]
        self.bm25 = {f: dataset.bm25[f][lo:hi] for f in dataset.lexical_fields}
        self.dense = {m: dataset.dense[m][lo:hi] for m in dataset.models}
        self.idf_mass = {f: float(dataset.idf_mass[f][i]) for f in dataset.lexical_fields}
        self.typical = {m: float(dataset.typical[m][i]) for m in dataset.models}

    def vector_score(self, model):
        """Elasticsearch's dot_product score, (1 + dot) / 2."""
        return (1 + self.dense[model]) / 2


class Dataset:
    def __init__(self, path, data_dir):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.name = self.meta["dataset"]
        self.lexical_fields = self.meta["lexical_fields"]
        self.models = self.meta["models"]
        self.query_ids = z["query_ids"]
        self.offsets = z["offsets"]
        self.docids = z["docids"]
        self.candidates = z["candidates"]
        self.bm25 = {f: z[f"bm25/{f}"] for f in self.lexical_fields}
        self.idf_mass = {f: z[f"idf_mass/{f}"] for f in self.lexical_fields}
        self.dense = {m: z[f"dense/{m}"] for m in self.models}
        self.typical = {m: z[f"typical/{m}"] for m in self.models}
        self.bayesian = {field: shards[0] for field, shards in self.meta["bayesian"].items() if shards}
        self.anchor_gap = {m: self._anchor_gap(m) for m in self.models}
        self.qrels = read_qrels(os.path.join(os.path.expanduser(data_dir), f"hybfusion-{self.name}", "qrels.tsv"))

    def _anchor_gap(self, model):
        # Elasticsearch's own anchors: a single-field linear multi_match boosts the vector clause by 1 / (positive - random)
        explanations = self.meta.get("linear_explanations", {}).get(model, [])
        if explanations and ")^" in explanations[0]:
            return 1.0 / float(explanations[0].rsplit(")^", 1)[1])
        anchors = self.meta["anchors"][model]
        return anchors["positive"] - anchors["random"]

    def queries(self):
        return [Query(self, i) for i in range(len(self.query_ids))]


def read_qrels(path):
    qrels = defaultdict(dict)
    with open(path) as f:
        for query_id, doc_id, score, _ in csv.reader(f, delimiter="\t"):
            qrels[query_id][doc_id] = int(score)
    return qrels


# ---- building blocks -------------------------------------------------------------------------------------------------


def top_k(scores, k=SIZE):
    """Mask of the k best scores; NaN never qualifies."""
    mask = np.zeros(len(scores), dtype=bool)
    valid = np.flatnonzero(~np.isnan(scores))
    if len(valid) > k:
        valid = valid[np.argpartition(-scores[valid], k - 1)[:k]]
    mask[valid] = True
    return mask


def ranks(scores, k=SIZE):
    """1-based rank within the top k, NaN outside it."""
    out = np.full(len(scores), np.nan)
    mask = top_k(scores, k)
    idx = np.flatnonzero(mask)
    out[idx[np.argsort(-scores[idx], kind="stable")]] = np.arange(1, len(idx) + 1)
    return out


def lexical_best_fields(q):
    """best_fields multi_match over the lexical fields: the best field's BM25."""
    stacked = np.vstack([q.bm25[f] for f in q.dataset.lexical_fields])
    return np.where(np.isnan(stacked).all(axis=0), np.nan, np.nanmax(np.nan_to_num(stacked, nan=-np.inf), axis=0))


def lexical_most_fields(q):
    """most_fields multi_match over the lexical fields: the sum of the fields' BM25."""
    stacked = np.vstack([q.bm25[f] for f in q.dataset.lexical_fields])
    return np.where(np.isnan(stacked).all(axis=0), np.nan, np.nansum(stacked, axis=0))


def knn(q, model, k=SIZE):
    """Vector scores of the k nearest candidates, NaN elsewhere."""
    v = q.vector_score(model)
    return np.where(top_k(v, k), v, np.nan)


def minmax(scores):
    valid = ~np.isnan(scores)
    if not valid.any():
        return scores
    lo, hi = np.nanmin(scores), np.nanmax(scores)
    return np.where(valid, 1.0 if abs(hi - lo) < 1e-6 else (scores - lo) / (hi - lo), np.nan)


def linear_text(q, share):
    """Text side of the linear multi_match type: each field's BM25 over its idf mass, times share / number of fields."""
    fields = q.dataset.lexical_fields
    total = np.full(len(q.docids), np.nan)
    for f in fields:
        if q.idf_mass[f] > 0:
            part = share / len(fields) * q.bm25[f] / q.idf_mass[f]
            total = np.where(np.isnan(total), part, np.where(np.isnan(part), total, total + part))
    return total


def add(*parts):
    """Sum where any part is defined; a candidate no part retrieves stays NaN."""
    stacked = np.vstack(parts)
    return np.where(np.isnan(stacked).all(axis=0), np.nan, np.nansum(stacked, axis=0))


# ---- the track's strategies ------------------------------------------------------------------------------------------


def fuse_lexical(q, model):
    return lexical_best_fields(q)


def fuse_semantic(q, model):
    return knn(q, model)


def fuse_rrf(q, model):
    lexical, semantic = ranks(lexical_most_fields(q)), ranks(knn(q, model))
    return add(1 / (RRF_RANK_CONSTANT + lexical), 1 / (RRF_RANK_CONSTANT + semantic))


def fuse_linear_minmax(q, model):
    lexical = lexical_most_fields(q)
    return add(minmax(np.where(top_k(lexical), lexical, np.nan)), minmax(knn(q, model)))


def fuse_linear_type(q, model):
    return add(linear_text(q, 0.5), 0.5 * knn(q, model) / q.dataset.anchor_gap[model])


def fuse_linear_dfs(q, model):
    text = linear_text(q, 0.5)
    v = q.vector_score(model)
    hits = top_k(v, max(SIZE, 10))
    offset = np.maximum(v - q.typical[model], 0)
    top = offset[hits].max() if hits.any() else 0.0
    scored = hits | top_k(text)
    semantic = np.where(scored, np.minimum(offset / top, 1) if top > 0 else 0.0, np.nan)
    return add(text, 0.5 * semantic)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fuse_bayesian(q, model):
    clauses = []
    for f in q.dataset.lexical_fields:
        p = q.dataset.bayesian[f]
        clauses.append(_sigmoid(p["alpha"] * (q.bm25[f] - p["beta"])))
    p = q.dataset.bayesian[f"semantic_{model}_text"]
    clauses.append(_sigmoid(p["alpha"] * (knn(q, model) - p["beta"])))
    # A clause without any match has no scorer in the force-merged segment, and LogOddsFusion returns a lone clause's probability
    present = [c for c in clauses if not np.isnan(c).all()]
    if len(present) == 1:
        return present[0]
    stacked = np.clip(np.vstack(clauses), PROBABILITY_CLAMP, 1 - PROBABILITY_CLAMP)
    logit = np.log(stacked / (1 - stacked))
    gated = np.where(logit > 20, logit, np.log1p(np.exp(np.minimum(logit, 20))))
    gated = np.where(np.isnan(stacked), np.nan, gated)
    n = len(clauses)
    summed = np.where(np.isnan(gated).all(axis=0), np.nan, np.nansum(gated, axis=0))
    return _sigmoid(summed / n * math.sqrt(n))


FUSIONS = {
    "lexical": fuse_lexical,
    "semantic": fuse_semantic,
    "bayesian": fuse_bayesian,
    "linear_type": fuse_linear_type,
    "rrf": fuse_rrf,
    "linear-minmax": fuse_linear_minmax,
    "linear_dfs": fuse_linear_dfs,
}


# ---- evaluation ------------------------------------------------------------------------------------------------------


def evaluate(dataset, queries, fusion, model):
    """nDCG@10 and @100 of each query, in query order, scoring a query without hits 0 like the track."""
    import pytrec_eval  # noqa: PLC0415

    results = {}
    for q in queries:
        scores = fusion(q, model)
        keep = top_k(scores)
        # float32, like the _score Elasticsearch returns: scores that differ only beyond float32 precision tie there too
        results[q.query_id] = {str(d): float(s) for d, s in zip(q.docids[keep], scores[keep].astype(np.float32))}
    evaluator = pytrec_eval.RelevanceEvaluator(dataset.qrels, {"ndcg_cut.10,100"})
    per_query = evaluator.evaluate({qid: results.get(qid, {}) for qid in results})
    ids = [q.query_id for q in queries]
    return (
        np.array([per_query.get(qid, {}).get("ndcg_cut_10", 0.0) for qid in ids]),
        np.array([per_query.get(qid, {}).get("ndcg_cut_100", 0.0) for qid in ids]),
        ids,
    )


def bootstrap_ci(deltas, rng):
    samples = rng.integers(0, len(deltas), size=(BOOTSTRAP_SAMPLES, len(deltas)))
    means = np.sort(deltas[samples].mean(axis=1))
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def load_check(label):
    path = label if label.endswith(".json") else os.path.join(RUNS_DIR, label, "results.json")
    run = json.load(open(path))
    by_key = {}
    for r in run["results"]:
        by_key[(r["dataset"], r["op"])] = dict(zip(r["query_ids"], r["ndcg_10_per_query"]))
    return by_key


def es_op_name(fusion, model, dataset):
    strategy, extra = ES_STRATEGY[fusion]
    name = f"relevance-{strategy}" + (f"-{extra}" if extra is not None else "")
    return name + (f"-{model}" if strategy != "lexical" else "")


def main():
    global np
    import numpy

    np = numpy
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signals-dir", default=SIGNALS_DIR, help=f"Default: {SIGNALS_DIR}")
    parser.add_argument("--data-dir", default=DATA_DIR, help=f"Where the bundles' qrels are. Default: {DATA_DIR}")
    parser.add_argument("--datasets", nargs="+", help="Default: every dataset in the signals directory")
    parser.add_argument("--models", nargs="+", help="Default: every model of each dataset's signals")
    parser.add_argument("--fusions", nargs="+", help="Default: all")
    parser.add_argument("--module", action="append", default=[], help="Python file with a FUSIONS dict of extra fusions")
    parser.add_argument("--baseline", help="Fusion to compare every other fusion with")
    parser.add_argument("--check", help="tools/local_eval.py label (or results.json) to compare per query with")
    args = parser.parse_args()

    fusions = dict(FUSIONS)
    # Modules with extra fusions "import fusion_lab" for the building blocks; give them this running instance
    sys.modules.setdefault("fusion_lab", sys.modules[__name__])
    for path in args.module:
        spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fusions.update(module.FUSIONS)
    names = args.fusions or list(fusions)
    unknown = [n for n in names + ([args.baseline] if args.baseline else []) if n not in fusions]
    if unknown:
        sys.exit(f"Unknown fusions {unknown}; known: {list(fusions)}")
    if args.baseline and args.baseline not in names:
        names = [args.baseline, *names]

    paths = sorted(glob.glob(os.path.join(os.path.expanduser(args.signals_dir), "*.npz")))
    if args.datasets:
        paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0] in args.datasets]
    if not paths:
        sys.exit(f"No signals in [{args.signals_dir}] for {args.datasets or 'any dataset'}")
    check = load_check(args.check) if args.check else None
    rng = np.random.default_rng(0)
    started = time.monotonic()

    rows = []  # (dataset, model, fusion, ndcg10 mean, delta, ci, check gap)
    means = defaultdict(list)
    for path in paths:
        dataset = Dataset(path, args.data_dir)
        queries = dataset.queries()
        for model in args.models or dataset.models:
            if model not in dataset.models:
                continue
            per_fusion = {name: evaluate(dataset, queries, fusions[name], model) for name in names}
            for name in names:
                ndcg10, _, ids = per_fusion[name]
                row = {"dataset": dataset.name, "model": model, "fusion": name, "ndcg10": ndcg10.mean()}
                means[(model, name)].append(ndcg10.mean())
                if args.baseline and name != args.baseline:
                    deltas = ndcg10 - per_fusion[args.baseline][0]
                    row["delta"] = deltas.mean()
                    row["ci"] = bootstrap_ci(deltas, rng)
                if check is not None and name in ES_STRATEGY:
                    es = check.get((dataset.name, es_op_name(name, model, dataset.name)))
                    if es is not None:
                        gaps = np.array([abs(v - es[qid]) for v, qid in zip(ndcg10, ids) if qid in es])
                        row["es"] = float(np.mean([es[qid] for qid in ids if qid in es]))
                        row["mean_abs_gap"] = float(gaps.mean())
                        row["queries_differ"] = int((gaps > 1e-4).sum())
                rows.append(row)

    header = f"{'dataset':<14} {'model':<13} {'fusion':<20} {'nDCG@10':>8}"
    if args.baseline:
        header += f" {'delta':>8} {'95% CI':>19}"
    if check is not None:
        header += f" {'ES':>8} {'mean|gap|':>10} {'differ':>7}"
    print(header)
    print("-" * len(header))
    for r in rows:
        line = f"{r['dataset']:<14} {r['model']:<13} {r['fusion']:<20} {r['ndcg10']:>8.4f}"
        if args.baseline:
            if "delta" in r:
                lo, hi = r["ci"]
                line += f" {r['delta']:>+8.4f} [{lo:+.4f}, {hi:+.4f}]{'*' if lo > 0 or hi < 0 else ''}"
            else:
                line += f" {'baseline':>8}"
        if check is not None and "es" in r:
            line += f" {r['es']:>8.4f} {r['mean_abs_gap']:>10.4f} {r['queries_differ']:>7}"
        print(line)
    if len(paths) > 1:
        print(f"\nMean over {len(paths)} datasets")
        for (model, name), values in means.items():
            if len(values) == len(paths):
                print(f"{model:<13} {name:<20} {sum(values) / len(values):.4f}")
    print(f"\n{len(paths)} datasets in {time.monotonic() - started:.1f} s")


if __name__ == "__main__":
    main()
