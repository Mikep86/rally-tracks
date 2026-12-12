import asyncio
import bisect
import bz2
import csv
import glob
import http.client
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
from collections import defaultdict
from typing import Dict

import elasticsearch
from esrally.track.params import BulkIndexParamSource

logger = logging.getLogger(__name__)

Qrels = Dict[str, Dict[str, int]]
Results = Dict[str, Dict[str, float]]

TRACK_DIR: str = os.path.dirname(__file__)
QUERIES_FILENAME: str = "queries.json.bz2"
QRELS_FILENAME: str = "qrels.tsv"
MOCK_SERVER_SCRIPT: str = "mock_embedding_server.py"

# semantic_text needs offsets into a single source field, although the vectors were computed from title + " " + body. The chunk is
# attributed to the first of these fields that a document has; offsets only affect highlighting.
CHUNK_SOURCE_FIELDS = ("body", "title")
# Vectors must be L2-normalized for dot_product similarity
NORM_TOLERANCE: float = 1e-2
NORM_SAMPLE_ROWS: int = 100
LEXICAL_CANDIDATE_DEPTH: int = 1000
SEMANTIC_CANDIDATE_DEPTH: int = 100


def semantic_field(model: str, field: str = "text") -> str:
    """The semantic_text field of a model's vectors of a source field; the default vectors embed text = title + " " + body."""
    return f"semantic_{model}_{field}"


def field_vector_semantic_fields(field_vectors: list) -> list:
    return [semantic_field(fv["model"], fv["field"]) for fv in field_vectors]


def inference_id(model: str) -> str:
    return f"mock-{model}"


def model_settings(settings: dict) -> dict:
    return {"task_type": "text_embedding", "dimensions": settings["dims"], "similarity": settings["similarity"], "element_type": "float"}


def bundle_dir(params, corpus=None) -> str:
    """The dataset bundle: the corpus's directory in the Rally data directory, next to documents.json.zst."""
    return os.path.join(os.path.expanduser(params["data-dir"]), corpus or params["corpus"])


def strategy_params_without_datasets(op: dict) -> dict:
    """A relevance op's "datasets" key only selects the datasets it runs on, so it is not part of the strategy."""
    return {key: value for key, value in op.items() if key != "datasets"}


def calc_ndcg_per_query(qrels: Qrels, results: Results, k_list: list, query_ids: list):
    """
    nDCG@k of each query in query_ids, in that order. A query with no hits scores 0 instead of being dropped, which pytrec_eval
    would do.
    """
    import pytrec_eval as pe

    evaluator = pe.RelevanceEvaluator(qrels, {f"ndcg_cut.{','.join(str(k) for k in k_list)}"})
    per_query = evaluator.evaluate({qid: results.get(qid, {}) for qid in query_ids})
    return {k: [per_query.get(qid, {}).get(f"ndcg_cut_{k}", 0.0) for qid in query_ids] for k in k_list}


# Prefix of the rally.log lines that carry per-query hits and fitted bayesian parameters, one JSON object per line, so that
# reliability plots can be drawn from the Rally log artifact of a run
DUMP_LOG_PREFIX: str = "bayesian-eval-dump"


def log_dump(record: dict):
    logger.info("%s %s", DUMP_LOG_PREFIX, json.dumps(record, separators=(",", ":")))


def relevance_op_name(strategy_params: dict) -> str:
    """The operation name the challenge gives a relevance op; keep in sync with the relevance_op_name macro in track.json."""
    if "name" in strategy_params:
        return strategy_params["name"]
    name = "relevance-" + strategy_params["strategy"]
    if "rank_constant" in strategy_params:
        name += f"-{strategy_params['rank_constant']}"
    if "normalizer" in strategy_params:
        name += f"-{strategy_params['normalizer']}"
    if "model" in strategy_params:
        name += f"-{strategy_params['model']}"
    if "field" in strategy_params:
        name += f"-{strategy_params['field']}"
    return name


def read_qrels(qrels_input_file):
    qrels = defaultdict(dict)
    with open(qrels_input_file, "r") as input_file:
        tsv_reader = csv.reader(input_file, delimiter="\t")
        for query_id, doc_id, score, _ in tsv_reader:
            qrels[query_id][doc_id] = int(score)
    return qrels


def read_queries(queries_input_file):
    # The custom inference service rejects requests whose substituted body still contains "${...}", such as ToolRet's
    # "Expand the product ${4(x-5)(x+8)}$." Splitting "${" leaves the analyzed terms unchanged.
    with bz2.open(queries_input_file, "rt") as input_file:
        return [
            {"query_id": q["query_id"], "text": q["text"].replace("${", "$ {"), "row": q["row"]} for q in map(json.loads, input_file)
        ]


def utf16_length(text: str) -> int:
    # semantic_text offsets index into Java strings, which count UTF-16 code units
    return len(text.encode("utf-16-le")) // 2


class ShardedVectors:
    """
    One model's vectors as stored in gs://elastic-ml-hybfusion/emb/<dataset>/<model>/ (or <model>.<field>/ for one field's
    vectors): float32 .npy files that, concatenated, hold one row per document (corpus_*.npy) or query (queries.npy). The files
    are memory-mapped and looked up by row.
    """

    def __init__(self, files, dims):
        import numpy as np

        if not files:
            raise FileNotFoundError("no vector files")
        self._arrays = [np.load(f, mmap_mode="r") for f in files]
        for f, a in zip(files, self._arrays):
            if a.dtype != np.float32 or a.ndim != 2 or a.shape[1] != dims:
                raise ValueError(f"[{f}] holds {a.dtype} {a.shape} but [{dims}] float32 dimensions are expected")
        self._starts = [0]
        for a in self._arrays:
            self._starts.append(self._starts[-1] + a.shape[0])
        self.rows = self._starts[-1]

    @classmethod
    def corpus(cls, bundle, vector_dir, dims):
        return cls(sorted(glob.glob(os.path.join(bundle, "emb", vector_dir, "corpus_*.npy"))), dims)

    @classmethod
    def queries(cls, bundle, model, dims):
        path = os.path.join(bundle, "emb", model, "queries.npy")
        return cls([path] if os.path.exists(path) else [], dims)

    def __getitem__(self, row):
        shard = bisect.bisect_right(self._starts, row) - 1
        return self._arrays[shard][row - self._starts[shard]]

    def check_norms(self, description, present=None):
        import numpy as np

        # Rows of documents without the field are zero vectors, so only present rows are sampled
        rows = np.flatnonzero(present) if present is not None else np.arange(self.rows)
        step = max(1, len(rows) // NORM_SAMPLE_ROWS)
        norms = [float(np.linalg.norm(self[int(row)])) for row in rows[::step]]
        worst = max(norms, key=lambda n: abs(n - 1.0))
        if abs(worst - 1.0) > NORM_TOLERANCE:
            raise ValueError(f"{description} are not L2-normalized (a sampled norm is [{worst}]); the model needs cosine similarity")


def load_present(bundle, vector_dir, document_count):
    """present.npy of one field's vectors: whether each document has the field. Rows without it hold zero vectors."""
    import numpy as np

    path = os.path.join(bundle, "emb", vector_dir, "present.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing [{path}]; copy it from the bucket with the field's vectors (see the track README)")
    present = np.load(path)
    if present.dtype != np.bool_ or present.shape != (document_count,):
        raise ValueError(f"[{path}] holds {present.dtype} {present.shape} but [{document_count}] booleans are expected")
    return present


class PrepareDatasetRunner:
    """
    Checks that the bundle holds what the race needs before anything is indexed: the queries and qrels files, and for every
    requested model vectors of the expected shape and norm, one per document and one per evaluated query.
    """

    async def __call__(self, es, params):
        # No request goes to Elasticsearch, so mark the timing boundaries Rally needs (as its own sleep runner does)
        es.on_request_start()
        try:
            self._check(params)
        finally:
            es.on_request_end()

    def _check(self, params):
        bundle = bundle_dir(params)
        missing = [f for f in (QUERIES_FILENAME, QRELS_FILENAME) if not os.path.exists(os.path.join(bundle, f))]
        if missing:
            raise FileNotFoundError(f"Missing {missing} in [{bundle}]; copy the converted bundle there (see the track README)")
        max_query_row = max(q["row"] for q in read_queries(os.path.join(bundle, QUERIES_FILENAME)))
        for model in params["models"]:
            dims = params["model-settings"][model]["dims"]
            try:
                corpus = ShardedVectors.corpus(bundle, model, dims)
                queries = ShardedVectors.queries(bundle, model, dims)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Missing vectors of model [{model}] in [{bundle}/emb/{model}]; copy them from the bucket (see the track README)"
                )
            if corpus.rows != params["document-count"]:
                raise ValueError(
                    f"Model [{model}] has [{corpus.rows}] document vectors but the corpus has [{params['document-count']}] documents"
                )
            if queries.rows <= max_query_row:
                raise ValueError(f"Model [{model}] has [{queries.rows}] query vectors but a query has row [{max_query_row}]")
            corpus.check_norms(f"Model [{model}]'s document vectors")
            queries.check_norms(f"Model [{model}]'s query vectors")
            logger.info("Model [%s]: [%s] document and [%s] query vectors of [%s] dimensions", model, corpus.rows, queries.rows, dims)
        # A field's queries.npy is a copy of its model's, so the mock embedding server's vectors of the model serve it too
        for fv in params.get("field-vectors", []):
            dims = params["model-settings"][fv["model"]]["dims"]
            try:
                corpus = ShardedVectors.corpus(bundle, fv["dir"], dims)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Missing vectors [{fv['dir']}] in [{bundle}/emb/{fv['dir']}]; copy them from the bucket (see the track README)"
                )
            if corpus.rows != params["document-count"]:
                raise ValueError(
                    f"Vectors [{fv['dir']}] have [{corpus.rows}] rows but the corpus has [{params['document-count']}] documents"
                )
            present = load_present(bundle, fv["dir"], params["document-count"])
            corpus.check_norms(f"Vectors [{fv['dir']}]", present)
            logger.info("Vectors [%s]: [%s] of [%s] documents have the field", fv["dir"], int(present.sum()), corpus.rows)

    def __repr__(self, *args, **kwargs):
        return "prepare-dataset"


class SemanticBulkParamSource:
    """
    Wraps Rally's standard bulk param source and rewrites each document so that every requested model's precomputed embedding
    reaches its semantic_text field through _inference_fields, which makes Elasticsearch skip inference at index time:

    - "row" is removed and used to look up the document's vector of each model.
    - _inference_fields.semantic_<model>_text carries one chunk with that vector, spanning the chunk source field.
    - _inference_fields.semantic_<model>_<field> of each field vector carries one chunk spanning that field, only for documents
      that have the field, so a missing field is an absent vector rather than a zero one.
    - The bulk action line gets _id=<docid>.
    """

    def __init__(self, track, params, **kwargs):
        self._inner = BulkIndexParamSource(track, params, **kwargs)
        self._bundle = bundle_dir(params)
        self._models = {m: params["model-settings"][m] for m in params["models"]}
        self._field_vectors = params.get("field-vectors", [])
        self.infinite = self._inner.infinite

    @property
    def corpora(self):
        # Rally discovers which corpora to download and prepare through this attribute
        return self._inner.corpora

    def partition(self, partition_index, total_partitions):
        return _SemanticBulkPartition(
            self._inner.partition(partition_index, total_partitions), self._bundle, self._models, self._field_vectors
        )


class _SemanticBulkPartition:
    def __init__(self, inner, bundle, models, field_vectors):
        self._inner = inner
        self._bundle = bundle
        self._models = models
        self._field_vectors = field_vectors
        # Opened on first use, in the process that indexes
        self._vectors = None
        self._field_vector_data = None
        self.infinite = inner.infinite

    @property
    def percent_completed(self):
        return self._inner.percent_completed

    def partition(self, partition_index, total_partitions):
        return self

    def params(self):
        if self._vectors is None:
            self._vectors = {m: ShardedVectors.corpus(self._bundle, m, s["dims"]) for m, s in self._models.items()}
            self._field_vector_data = []
            for fv in self._field_vectors:
                vectors = ShardedVectors.corpus(self._bundle, fv["dir"], self._models[fv["model"]]["dims"])
                self._field_vector_data.append((fv, vectors, load_present(self._bundle, fv["dir"], vectors.rows)))
        p = self._inner.params()
        body = p["body"]
        body_was_str = isinstance(body, str)
        body_bytes = body.encode("utf-8") if body_was_str else body
        new_body = self._rewrite_body(body_bytes)
        p["body"] = new_body.decode("utf-8") if body_was_str else new_body
        return p

    def _rewrite_body(self, body_bytes):
        lines = [line for line in body_bytes.split(b"\n") if line]
        if len(lines) % 2 != 0:
            raise ValueError(f"Expected action/document line pairs in bulk body but got [{len(lines)}] lines")
        out = []
        for i in range(0, len(lines), 2):
            action = json.loads(lines[i])
            doc = json.loads(lines[i + 1])
            verb = next(iter(action))
            action[verb]["_id"] = doc["docid"]
            out.append(json.dumps(action, separators=(",", ":")).encode("utf-8"))
            out.append(json.dumps(self._rewrite_doc(doc), separators=(",", ":")).encode("utf-8"))
        out.append(b"")
        return b"\n".join(out)

    def _inference_field(self, model, source_field, text, vector):
        return {
            "inference": {
                "inference_id": inference_id(model),
                "model_settings": model_settings(self._models[model]),
                "chunks": {source_field: [{"start_offset": 0, "end_offset": utf16_length(text), "embeddings": vector.tolist()}]},
            }
        }

    def _rewrite_doc(self, doc):
        row = doc.pop("row")
        # A document without any text field (FiQA2018 and TRECCOVID have some) gets no vector, since there is nothing to embed
        source_field = next(
            (f for f in CHUNK_SOURCE_FIELDS if f in doc),
            next((f for f, v in doc.items() if f != "docid" and isinstance(v, str)), None),
        )
        inference_fields = {}
        if source_field is not None:
            inference_fields = {
                semantic_field(model): self._inference_field(model, source_field, doc[source_field], self._vectors[model][row])
                for model in self._models
            }
        for fv, vectors, present in self._field_vector_data:
            if bool(present[row]) != (fv["field"] in doc):
                raise ValueError(
                    f"Document [{doc['docid']}] {'lacks' if present[row] else 'has'} field [{fv['field']}] but [{fv['dir']}/present.npy] "
                    f"says otherwise; the vectors do not match the documents"
                )
            if present[row]:
                inference_fields[semantic_field(fv["model"], fv["field"])] = self._inference_field(
                    fv["model"], fv["field"], doc[fv["field"]], vectors[row]
                )
        doc["_inference_fields"] = inference_fields
        return doc


class CheckDocumentCountRunner:
    """
    Fails the race when the index holds fewer documents than the corpus. Rally ends a bulk client without an error when its
    param source raises StopIteration, so a bug there would otherwise go unnoticed and leave the index partly filled.
    """

    async def __call__(self, es, params):
        index = params["index"]
        expected = params["document-count"]
        response = await es.count(index=index)
        actual = response["count"]
        if params.get("ingest-percentage", 100) < 100:
            logger.info("Index [%s] holds [%s] of [%s] documents (ingest-percentage below 100)", index, actual, expected)
        elif actual != expected:
            raise ValueError(f"Index [{index}] holds [{actual}] documents but the corpus has [{expected}]")
        return {"weight": 1, "unit": "ops", "success": True, "document-count": actual}

    def __repr__(self, *args, **kwargs):
        return "check-document-count"


def _mock_server_paths(port):
    base = os.path.join(tempfile.gettempdir(), f"hybfusion-eval-mock-{port}")
    return f"{base}.pid", f"{base}.log", f"{base}.embeddings.json"


def _mock_server_healthy(port):
    # http.client rather than urllib: urllib looks up system proxy settings, which crashes forked Rally workers on macOS
    connection = http.client.HTTPConnection("localhost", port, timeout=2)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except OSError:
        return False
    finally:
        connection.close()


class StartMockEmbeddingServerRunner:
    """
    Writes the evaluated queries' vectors of every requested model to a JSON file, then starts the mock embedding server on it
    as a detached process on the load driver so it outlives the Rally worker that started it. The server only needs the
    standard library. It is stopped by the stop-mock-embedding-server operation.
    """

    async def __call__(self, es, params):
        es.on_request_start()
        try:
            await self._start(params)
        finally:
            es.on_request_end()

    @staticmethod
    def _write_embeddings(params, embeddings_file):
        import numpy as np

        # One server for every dataset of the race. A query text found in two datasets gets the same model's vector in both.
        embeddings = {model: {} for model in params["models"]}
        for corpus in params["corpora"]:
            bundle = bundle_dir(params, corpus)
            queries = read_queries(os.path.join(bundle, QUERIES_FILENAME))
            for model in params["models"]:
                vectors = np.load(os.path.join(bundle, "emb", model, "queries.npy"), mmap_mode="r")
                embeddings[model].update((q["text"], vectors[q["row"]].tolist()) for q in queries)
        with open(embeddings_file, "w") as f:
            json.dump(embeddings, f)

    async def _start(self, params):
        port = params["port"]
        pid_file, log_file, embeddings_file = _mock_server_paths(port)
        if _mock_server_healthy(port):
            logger.info("Mock embedding server already running on port [%s]", port)
            return
        self._write_embeddings(params, embeddings_file)
        process = subprocess.Popen(
            [
                sys.executable,
                os.path.join(TRACK_DIR, MOCK_SERVER_SCRIPT),
                "--embeddings-file",
                embeddings_file,
                "--port",
                str(port),
                "--log-file",
                log_file,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        with open(pid_file, "w") as f:
            f.write(str(process.pid))
        for _ in range(60):
            if _mock_server_healthy(port):
                logger.info("Started mock embedding server on port [%s] with pid [%s], logging to [%s]", port, process.pid, log_file)
                return
            if process.poll() is not None:
                break
            await asyncio.sleep(0.5)
        raise RuntimeError(f"Mock embedding server did not become healthy on port [{port}]; see [{log_file}]")

    def __repr__(self, *args, **kwargs):
        return "start-mock-embedding-server"


class StopMockEmbeddingServerRunner:
    async def __call__(self, es, params):
        es.on_request_start()
        try:
            self._stop(params["port"])
        finally:
            es.on_request_end()

    def _stop(self, port):
        pid_file, _, _ = _mock_server_paths(port)
        if not os.path.exists(pid_file):
            logger.info("No mock embedding server pid file at [%s]", pid_file)
            return
        with open(pid_file) as f:
            pid = int(f.read().strip())
        try:
            os.kill(pid, signal.SIGTERM)
            logger.info("Stopped mock embedding server with pid [%s]", pid)
        except ProcessLookupError:
            logger.info("Mock embedding server with pid [%s] was not running", pid)
        os.remove(pid_file)

    def __repr__(self, *args, **kwargs):
        return "stop-mock-embedding-server"


def _local_address_towards(es):
    """
    The address of this load driver as seen from the first Elasticsearch node, so that a remote node can reach the mock
    embedding server. Connecting a UDP socket only selects a route; no packets are sent.
    """
    try:
        es_host = es.transport.node_pool.all()[0].config.host
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((es_host, 9))
            return s.getsockname()[0]
    except (AttributeError, IndexError, OSError) as e:
        logger.warning("Could not determine the route to Elasticsearch [%s]; falling back to the host name's address", e)
        return socket.gethostbyname(socket.gethostname())


class PutMockInferenceEndpointsRunner:
    """
    (Re)creates one custom-service text_embedding endpoint per requested model, pointing at that model's path on the mock
    embedding server. Its dimensions and similarity match the model_settings written into _inference_fields at index time.
    """

    async def __call__(self, es, params):
        host = _local_address_towards(es) if params["host"] == "auto" else params["host"]
        for model in params["models"]:
            settings = params["model-settings"][model]
            url = f"http://{host}:{params['port']}/embed/{model}"
            logger.info("Creating inference endpoint [%s] for mock embedding server at [%s]", inference_id(model), url)
            path = f"/_inference/text_embedding/{inference_id(model)}"
            try:
                await es.perform_request(method="DELETE", path=path, params={"force": "true"})
            except elasticsearch.NotFoundError:
                pass
            await es.perform_request(
                method="PUT",
                path=path,
                headers={"Content-Type": "application/json"},
                body={
                    "service": "custom",
                    "service_settings": {
                        "url": url,
                        "request": '{"input": ${input}}',
                        "response": {"json_parser": {"text_embeddings": "$.embeddings[*].embedding"}},
                        "dimensions": settings["dims"],
                        "similarity": settings["similarity"],
                    },
                },
            )

    def __repr__(self, *args, **kwargs):
        return "put-mock-inference-endpoints"


def build_search_body(strategy_params, text, size, lexical_fields, models):
    """
    The search request of one strategy. Lexical strategies default to the dataset's lexical fields. The others use the
    semantic_text field of the op's "model" (default: the first indexed model), and fused strategies default to the lexical
    fields plus that semantic field; "fields" can list several semantic fields to fuse models.
    """
    strategy = strategy_params["strategy"]
    model = strategy_params.get("model", models[0])
    if model not in models:
        raise ValueError(f"Strategy {strategy_params} uses model [{model}], which is not indexed; indexed models are {models}")
    fields = strategy_params.get("fields", lexical_fields + [semantic_field(model)])
    if strategy == "lexical":
        body = {"query": {"multi_match": {"query": text, "type": "best_fields", "fields": strategy_params.get("fields", lexical_fields)}}}
    elif strategy == "semantic":
        body = {"query": {"semantic": {"field": strategy_params.get("field", semantic_field(model)), "query": text}}}
    elif strategy == "bayesian":
        body = {"query": {"multi_match": {"query": text, "type": "bayesian", "fields": fields}}}
    elif strategy == "linear_type":
        # the [linear] multi_match type, not the linear retriever of the "linear" strategy
        body = {"query": {"multi_match": {"query": text, "type": "linear", "fields": fields}}}
    elif strategy == "rrf":
        rrf = {"fields": fields, "query": text, "rank_window_size": strategy_params.get("rank_window_size", size)}
        if "rank_constant" in strategy_params:
            rrf["rank_constant"] = strategy_params["rank_constant"]
        body = {"retriever": {"rrf": rrf}}
    elif strategy == "linear":
        linear = {"fields": fields, "query": text, "rank_window_size": strategy_params.get("rank_window_size", size)}
        if "normalizer" in strategy_params:
            linear["normalizer"] = strategy_params["normalizer"]
        body = {"retriever": {"linear": linear}}
    elif strategy == "linear_dfs":
        # The linear retriever's [fused] normalizer: one search that Elasticsearch runs as dfs_query_then_fetch. Its window is the
        # request's size, so rank_window_size does not apply.
        body = {"retriever": {"linear": {"fields": fields, "query": text, "normalizer": "fused"}}}
    else:
        raise ValueError(
            f"Unknown strategy [{strategy}]; expected one of lexical, semantic, bayesian, linear_type, rrf, linear, linear_dfs"
        )
    body["size"] = size
    body["_source"] = False
    return body


class _DatasetParamSource:
    """Base of the param sources that need the dataset's queries, which are read from the bundle on first use."""

    def __init__(self, track, params, **kwargs):
        # Required: a race declares one index per dataset
        self._index_name = params["index"]
        self._dataset = params["dataset"]
        self._size = params.get("size", 100)
        self._bundle = bundle_dir(params)
        self._lexical_fields = params["lexical-fields"]
        self._models = params["models"]
        self._queries = None
        self.infinite = True

    def partition(self, partition_index, total_partitions):
        return self

    def _common_params(self):
        if self._queries is None:
            self._queries = read_queries(os.path.join(self._bundle, QUERIES_FILENAME))
        return {
            "dataset": self._dataset,
            "index": self._index_name,
            "size": self._size,
            "lexical-fields": self._lexical_fields,
            "models": self._models,
            "queries": self._queries,
        }


class RelevanceParamSource(_DatasetParamSource):
    def __init__(self, track, params, **kwargs):
        super().__init__(track, params, **kwargs)
        self._strategy_params = strategy_params_without_datasets(params["strategy-params"])
        self._qrels = None

    def params(self):
        if self._qrels is None:
            self._qrels = read_qrels(os.path.join(self._bundle, QRELS_FILENAME))
        return {**self._common_params(), "strategy-params": self._strategy_params, "qrels": self._qrels}


class RelevanceRunner:
    """
    Runs every judged query with one retrieval strategy and reports mean nDCG@10 and nDCG@100 against the qrels, plus each
    query's nDCG in query order, so that strategies can be compared per query. For the bayesian strategy, whose scores are
    probabilities, it also logs each query's hits with their scores (see log_dump).
    """

    async def __call__(self, es, params):
        strategy_params = params["strategy-params"]
        dataset = params["dataset"]
        size = params["size"]
        op_name = relevance_op_name(strategy_params)
        dump_hits = strategy_params["strategy"] == "bayesian"
        results = defaultdict(dict)
        query_ids = []
        for query in params["queries"]:
            query_ids.append(query["query_id"])
            # perform_request rather than es.search: the client bundled with Rally rejects body keys it doesn't know, like retriever
            response = await es.perform_request(
                method="POST",
                path=f"/{params['index']}/_search",
                params={"request_cache": "false"},
                headers={"Content-Type": "application/json"},
                body=build_search_body(strategy_params, query["text"], size, params["lexical-fields"], params["models"]),
            )
            hits = response["hits"]["hits"]
            for hit in hits:
                results[query["query_id"]][hit["_id"]] = hit["_score"]
            if dump_hits:
                log_dump(
                    {
                        "kind": "hits",
                        "dataset": dataset,
                        "op": op_name,
                        "query_id": query["query_id"],
                        "hits": [[h["_id"], h["_score"]] for h in hits],
                    }
                )

        per_query = calc_ndcg_per_query(params["qrels"], results, [10, 100], query_ids)
        result = {
            **strategy_params,
            "dataset": dataset,
            "size": size,
            "queries": len(query_ids),
            "queries_with_hits": len(results),
            "ndcg_10": sum(per_query[10]) / len(query_ids) if query_ids else 0.0,
            "ndcg_100": sum(per_query[100]) / len(query_ids) if query_ids else 0.0,
            "query_ids": query_ids,
            # JSON strings, not float arrays: dynamic mapping turns a float array of 128 to 4096 values into a dense_vector,
            # whose dimension count then rejects runs with a different number of queries in the same metrics index
            "ndcg_10_per_query_json": json.dumps([round(v, 6) for v in per_query[10]]),
            "ndcg_100_per_query_json": json.dumps([round(v, 6) for v in per_query[100]]),
        }
        logger.info(
            "Relevance results: %s",
            {key: value for key, value in result.items() if key not in ("query_ids", "ndcg_10_per_query_json", "ndcg_100_per_query_json")},
        )
        # Per-query nDCG in the log too, so that a race without a metrics store can be compared per query (tools/local_eval.py)
        log_dump(
            {
                "kind": "ndcg",
                "dataset": dataset,
                "op": op_name,
                "strategy": strategy_params["strategy"],
                "model": strategy_params.get("model"),
                "query_ids": query_ids,
                "ndcg_10": [round(v, 6) for v in per_query[10]],
                "ndcg_100": [round(v, 6) for v in per_query[100]],
            }
        )
        return result

    def __repr__(self, *args, **kwargs):
        return "relevance"


class BayesianCalibrationParamSource(_DatasetParamSource):
    """
    Fields default to the lexical fields plus every indexed semantic field, field vectors included; candidate depths default to
    LEXICAL_CANDIDATE_DEPTH for lexical and SEMANTIC_CANDIDATE_DEPTH for semantic fields.
    """

    def __init__(self, track, params, **kwargs):
        super().__init__(track, params, **kwargs)
        semantic_fields = [semantic_field(m) for m in self._models] + field_vector_semantic_fields(params.get("field-vectors", []))
        self._fields = params.get("fields", self._lexical_fields + semantic_fields)
        default_depths = {f: SEMANTIC_CANDIDATE_DEPTH if f in semantic_fields else LEXICAL_CANDIDATE_DEPTH for f in self._fields}
        self._candidate_depths = params.get("candidate-depths", default_depths)
        self._candidate_scores = params.get("candidate-scores", True)
        self._fused_strategies = [strategy_params_without_datasets(op) for op in params.get("fused-strategies", [])]

    def params(self):
        return {
            **self._common_params(),
            "fields": self._fields,
            "candidate-scores": self._candidate_scores,
            "candidate-depths": self._candidate_depths,
            "fused-strategies": self._fused_strategies,
        }


PARAMETER_PATTERN = re.compile(r"(alpha|beta|baseRate)=([-+0-9.eE]+)")


class BayesianCalibrationRunner:
    """
    Records what reliability plots of each bayesian signal need, through log_dump:
    - the bayesian parameters each field was fitted with, read from a _validate/query explanation of a single-field bayesian
      multi_match ("kind": "parameters", one record per field and shard);
    - for every judged query and field, the hits of a single-field bayesian multi_match with their scores, which are that
      field's calibrated probabilities ("kind": "hits", op "calibration-<field>");
    - with candidate-scores, every field's probability for each query's candidates ("kind": "scores"), so that fusion can be
      replayed offline with other parameters. The candidates are the union of each field's top candidate-depths[field] hits
      (default: size) and the top size hits of each strategy in fused-strategies. A candidate that a field does not match
      has no probability for it (null), as in the fusion.
    The parameters are also returned, so they are stored with the operation's metrics.
    """

    @staticmethod
    async def _search(es, index, body):
        return await es.perform_request(
            method="POST",
            path=f"/{index}/_search",
            params={"request_cache": "false"},
            headers={"Content-Type": "application/json"},
            body=body,
        )

    @staticmethod
    def _field_query(field, text):
        return {"multi_match": {"query": text, "type": "bayesian", "fields": [field]}}

    async def __call__(self, es, params):
        dataset, index, size, fields, queries = params["dataset"], params["index"], params["size"], params["fields"], params["queries"]
        candidate_scores = params["candidate-scores"]
        # A judged query, so that the mock embedding server can embed it for the semantic fields
        probe = queries[0]["text"]
        parameters = {}
        for field in fields:
            response = await es.perform_request(
                method="POST",
                path=f"/{index}/_validate/query",
                params={"explain": "true", "rewrite": "true"},
                headers={"Content-Type": "application/json"},
                body={"query": {"multi_match": {"query": probe, "type": "bayesian", "fields": [field]}}},
            )
            explanations = [e.get("explanation", "") for e in response["explanations"]]
            per_shard = []
            for explanation in explanations:
                found = {name: float(value) for name, value in PARAMETER_PATTERN.findall(explanation)}
                per_shard.append(found)
                log_dump({"kind": "parameters", "dataset": dataset, "field": field, "parameters": found, "explanation": explanation})
            parameters[field] = per_shard[0] if per_shard else {}
        candidate_counts = []
        for query in queries:
            # a dict rather than a set, to keep the candidates in the order they were found
            candidates = {}
            for field in fields:
                depth = max(size, params["candidate-depths"].get(field, size)) if candidate_scores else size
                body = {"query": self._field_query(field, query["text"]), "size": depth, "_source": False}
                response = await self._search(es, index, body)
                hits = [[h["_id"], h["_score"]] for h in response["hits"]["hits"]]
                log_dump(
                    {
                        "kind": "hits",
                        "dataset": dataset,
                        "op": f"calibration-{field}",
                        "field": field,
                        "query_id": query["query_id"],
                        "hits": hits[:size],
                    }
                )
                candidates.update((doc, None) for doc, _ in hits)
            if candidate_scores:
                for strategy_params in params["fused-strategies"]:
                    body = build_search_body(strategy_params, query["text"], size, params["lexical-fields"], params["models"])
                    response = await self._search(es, index, body)
                    candidates.update((h["_id"], None) for h in response["hits"]["hits"])
                ids = list(candidates)
                scores = {doc: [None] * len(fields) for doc in ids}
                for i, field in enumerate(fields):
                    # Elasticsearch applies the ids filter to a vector field's kNN search as a pre-filter, so every candidate
                    # gets a vector probability, not only the approximate top k
                    response = await self._search(
                        es,
                        index,
                        {
                            "query": {"bool": {"must": [self._field_query(field, query["text"])], "filter": [{"ids": {"values": ids}}]}},
                            "size": len(ids),
                            "_source": False,
                        },
                    )
                    for h in response["hits"]["hits"]:
                        scores[h["_id"]][i] = h["_score"]
                rows = [[doc, *scores[doc]] for doc in ids]
                log_dump({"kind": "scores", "dataset": dataset, "query_id": query["query_id"], "fields": fields, "scores": rows})
                candidate_counts.append(len(ids))
        result = {"dataset": dataset, "fields": fields, "queries": len(queries), "size": size, "parameters": parameters}
        if candidate_counts:
            result["mean_candidates"] = sum(candidate_counts) / len(candidate_counts)
        logger.info("Bayesian calibration parameters for dataset [%s]: %s", dataset, parameters)
        return result

    def __repr__(self, *args, **kwargs):
        return "bayesian-calibration"


def register(registry):
    registry.register_runner("prepare-dataset", PrepareDatasetRunner(), async_runner=True)
    registry.register_param_source("semantic-bulk-param-source", SemanticBulkParamSource)
    registry.register_param_source("relevance-param-source", RelevanceParamSource)
    registry.register_runner("start-mock-embedding-server", StartMockEmbeddingServerRunner(), async_runner=True)
    registry.register_runner("stop-mock-embedding-server", StopMockEmbeddingServerRunner(), async_runner=True)
    registry.register_runner("put-mock-inference-endpoints", PutMockInferenceEndpointsRunner(), async_runner=True)
    registry.register_runner("check-document-count", CheckDocumentCountRunner(), async_runner=True)
    registry.register_runner("relevance", RelevanceRunner(), async_runner=True)
    registry.register_param_source("bayesian-calibration-param-source", BayesianCalibrationParamSource)
    registry.register_runner("bayesian-calibration", BayesianCalibrationRunner(), async_runner=True)
