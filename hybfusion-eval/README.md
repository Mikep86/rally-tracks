## Hybfusion relevance track

This track compares the relevance of hybrid retrieval strategies (`bayesian` and `linear` `multi_match` types, `rrf` and `linear` retrievers) against lexical and semantic search on the hybfusion datasets.
Each retrieval strategy runs the dataset's evaluated queries and reports nDCG@10 and nDCG@100 against its qrels.
It runs the same operations and strategies as [`dbpedia-entity-bayesian-eval`](../dbpedia-entity-bayesian-eval), on any dataset of a registry.

### Datasets and models

`registry.j2` holds what differs between datasets and models:

* `MODELS`: the embedding models, with their dimensions, similarity and `dense_vector` index type.
* `DATASETS`: per dataset, the text fields of its documents (`fields`), the fields that strategies query by default (`lexical_fields`), the evaluated split, the models with vectors, and the corpus file stats.

| Dataset | Documents | Test queries | Fields |
|---|---|---|---|
| ArguAna | 8,674 | 492 | title, body |
| CQADupstackEnglishRetrieval | 40,221 | 549 | title, body |
| CQADupstackGamingRetrieval | 45,301 | 558 | title, body |
| CQADupstackGisRetrieval | 37,637 | 310 | title, body |
| CQADupstackMathematicaRetrieval | 16,705 | 281 | title, body |
| CQADupstackPhysicsRetrieval | 38,316 | 363 | title, body |
| CQADupstackProgrammersRetrieval | 32,176 | 307 | title, body |
| CQADupstackStatsRetrieval | 42,269 | 228 | title, body |
| CQADupstackTexRetrieval | 68,184 | 1,017 | title, body |
| CQADupstackUnixRetrieval | 47,382 | 375 | title, body |
| CQADupstackWebmastersRetrieval | 17,405 | 177 | title, body |
| CQADupstackWordpressRetrieval | 48,605 | 190 | title, body |
| FiQA2018 | 57,638 | 648 | body |
| NFCorpus | 3,633 | 323 | title, body |
| SCIDOCS | 25,657 | 350 | title, body |
| STaRKAmazon | 957,192 | 1,642 | title, body, brand, category, color, details, also_buy, also_view, reviews, qa |
| STaRKMag | 700,244 | 2,665 | title, body, venue, year, authors, institutions, fields_of_study, cites, cited_by |
| STaRKPrime | 129,375 | 2,801 | title, body, type, relations |
| SciFact | 5,183 | 300 | title, body |
| TRECCOVID | 171,332 | 50 | title, body |
| ToolRet | 44,453 | 7,960 | title, body, parameters, other, category |
| Touche2020 | 382,545 | 49 | title, body |

The 11 CQADupstack sets are the subforums of one StackExchange corpus, each a separate dataset.
The lexical strategies query every field of the table by default, including the STaRK and ToolRet fields beyond `title` and `body`.
The STaRK bundles are large: STaRKAmazon's `strong` vectors alone take 3.7 GB, and its `large` vectors about 9.8 GB.

| Model | Embedding model | Dimensions |
|---|---|---|
| `small` | [MongoDB/mdbr-leaf-ir](https://huggingface.co/MongoDB/mdbr-leaf-ir) | 768 |
| `strong` | [jinaai/jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) | 1024 |
| `strong_trunc` | `strong` truncated | 256 |
| `large` | [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | 2560 |

The vectors were computed from `title + " " + body` only, even for datasets with more fields, and are L2-normalized, so the semantic fields use `dot_product` similarity.

### Dataset bundles

The track reads one bundle per dataset from the corpus directory in the Rally data directory, `~/.rally/benchmarks/data/hybfusion-<dataset>/`:

* `documents.json.zst`: one document per line, with `row` (its position in the source corpus), `docid` and every text field except the concatenated `text` and `text_all` columns of the source.
  Fields that are empty in every document are left out.
* `queries.json.bz2`: the evaluated queries that have qrels, with `query_id`, `text` and `row` (the query's position in the source queries file).
* `qrels.tsv`: `query_id`, `doc_id`, grade and `0`, tab separated.
* `emb/<model>/corpus_*.npy` and `emb/<model>/queries.npy`: the model's vectors, unchanged from the source bucket.
  The `corpus_*.npy` files hold one float32 row per document in `row` order, and `queries.npy` one row per query in `row` order.

`tools/convert.py` writes the text files from the parquet files of `gs://elastic-ml-hybfusion/data/<dataset>/` and prints the dataset's registry entry:

```
python tools/convert.py SciFact --out /path/to/bundles
```

It needs `pyarrow` and the `gcloud` and `zstd` command line tools.
The vectors are copied from the bucket as they are:

```
gcloud storage cp 'gs://elastic-ml-hybfusion/emb/SciFact/strong/*.npy' /path/to/bundles/hybfusion-SciFact/emb/strong/
```

The bundles are not hosted, so copy them to the load driver before running the track, for example with `scp -r /path/to/bundles/hybfusion-SciFact <load-driver>:~/.rally/benchmarks/data/`.
Rally then finds the corpus file and skips the download.
Before indexing, the `prepare-dataset` operation checks that the queries, qrels and every requested model's vectors are present, that the vector counts match the documents and queries, and that the vectors are L2-normalized.

### Indexing

At index time, a bulk param source looks up each document's vector of every requested model by `row` and writes it into the `_inference_fields` metadata field, so Elasticsearch skips inference for the `semantic_<model>_text` fields.
Each document becomes a single chunk attributed to its `body` field (or `title` when it has no body).
A document without any text field, as a few in FiQA2018 and TRECCOVID are, is indexed without vectors.
After indexing, the `check-document-count` operation fails the race when the index holds fewer documents than the corpus.
Every index also has a `text` field, filled from `title` and `body` with `copy_to`, so that BM25 over `text` scores the same text the `semantic_<model>_text` vectors embed.
Other fields, such as the extra STaRK and ToolRet fields, are not copied into it.
Datasets with `text_all_fields` in the registry also get a `text_all` field, filled with `copy_to` from those fields (see [Everything in one field](#everything-in-one-field)).
`bbq_disk` requires an Enterprise or trial license.

### Query embeddings

The track starts a mock embedding server (`mock_embedding_server.py`) on the load driver, which returns the stored vector of each evaluated query text at `/embed/<model>` and rejects any other input.
Elasticsearch reaches it through one inference endpoint per model, `mock-<model>`, using the `custom` service.
The Elasticsearch nodes must be able to reach the load driver on `mock_embedding_port`.
By default (`mock_embedding_host: auto`), the endpoint URL uses the load driver's address on the route to the first Elasticsearch node.

The track sets the `xpack.inference.skip_validate_and_start` cluster setting so that creating the endpoints does not send validation requests.

### Retrieval strategies

| Strategy | Request |
|---|---|
| `lexical` | `multi_match` (`best_fields`) on the lexical fields |
| `semantic` | `semantic` query on `semantic_<model>_text`, or the op's `field` |
| `bayesian` | `multi_match` (`bayesian`) on the lexical fields and `semantic_<model>_text` |
| `linear_type` | `multi_match` (`linear`) on the lexical fields and `semantic_<model>_text` |
| `rrf` | `rrf` retriever with the lexical fields and `semantic_<model>_text` as `fields` |
| `linear` | `linear` retriever with the lexical fields and `semantic_<model>_text` as `fields` |
| `linear_dfs` | `linear` retriever with the lexical fields and `semantic_<model>_text` as `fields` and the `fused` normalizer |

`linear_dfs` runs one search, which Elasticsearch executes as `dfs_query_then_fetch`.
Each shard gives every document in its window both a lexical and a vector score, and the vector scores are normalized across shards.
Its window is the request's `size` (`relevance_size`), so `rank_window_size` does not apply.

`<model>` is the operation's `model`, or the first of `models` when it has none.
To fuse several models, list their semantic fields in `fields`.
Example:

```json
[
  {"strategy": "semantic", "model": "strong"},
  {"strategy": "semantic", "model": "small"},
  {"strategy": "bayesian", "fields": ["title", "body", "semantic_strong_text", "semantic_small_text"], "name": "relevance-bayesian-2models"}
]
```

### Per-field vectors

`semantic_<model>_text` holds the model's vector of `text`, the concatenation `title + " " + body`.
Some datasets also have vectors of single fields, listed per model in the registry's `field_vectors`.
Each `"<model>.<field>"` entry of the `field_vectors` track parameter is indexed as a `semantic_<model>_<field>` field, which uses the model's inference endpoint.
Its model must be one of `models`.
In a race over several datasets, each dataset indexes the entries it has, and the track fails to render only if no dataset of the race has an entry.

Only documents that have the field get a vector, so a missing field is an absent signal rather than the vector of an empty string.
The field's vectors come from `emb/<model>.<field>/` in the bundle, with `present.npy`, which marks the documents that have the field:

```
gcloud storage cp 'gs://elastic-ml-hybfusion/emb/ToolRet/strong.parameters/corpus_*.npy' 'gs://elastic-ml-hybfusion/emb/ToolRet/strong.parameters/present.npy' /path/to/bundles/hybfusion-ToolRet/emb/strong.parameters/
```

Queries have one vector per model whatever the field, so the field's `queries.npy` is not needed.
Strategies fuse per-field vectors through `fields`, and a `semantic` op queries one through `field`.
Example on ToolRet with `field_vectors: ["strong.title", "strong.parameters"]`:

```json
[
  {"strategy": "semantic", "field": "semantic_strong_parameters"},
  {"strategy": "linear_type", "fields": ["title", "body", "parameters", "semantic_strong_text", "semantic_strong_title", "semantic_strong_parameters"], "name": "relevance-linear_type-perfield"}
]
```

Bayesian BM25 parameters are estimated per shard after a merge, so the schedule force-merges the index and waits for the estimate before evaluating.
The wait needs parameters for every lexical and semantic field on every shard, an idle generic thread pool (where shards run their estimates), and the same parameters on two polls in a row.

### Everything in one field

STaRKAmazon, STaRKMag, STaRKPrime and ToolRet have a concatenated variant in the bucket, `<dataset>-all`, whose manifest names the dataset in `derived_from`.
Its `text` is the source corpus's `text_all` column: each non-empty field as `<field>: <value>`, one per line.
Its vectors in `emb/<dataset>-all/<model>/` embed that text, for all four models.

The track indexes it as part of the source dataset rather than as a dataset of its own:

* `text_all` is a text field filled with `copy_to` from the fields of the registry's `text_all_fields`, the ones the column joins.
  These are every field on STaRK, and every field but `category` on ToolRet.
  It differs from the `text_all` column only by the `<field>:` labels, which BM25 would score close to zero anyway.
* The variant's vectors are the `text_all` field vectors of each model, `semantic_<model>_text_all`, through `field_vectors` entries such as `"strong.text_all"`.
  Every document with a `body` or `title` has one, with its chunk attributed to that field as for the default vectors, so no `present.npy` is needed.
  The variant's query vectors match the source's to a cosine of 0.9999, so the model's query vectors serve them.

Copy the vectors into the bundle as the field's:

```
gcloud storage cp 'gs://elastic-ml-hybfusion/emb/STaRKPrime-all/strong/corpus_*.npy' /path/to/bundles/hybfusion-STaRKPrime/emb/strong.text_all/
```

The `text-all` config of `tools/track_params.py` runs every strategy over `text_all` and `semantic_<model>_text_all` only, with the same operation names as the `lexical-dense` config:

```
python tools/track_params.py text-all --models strong > params.json
```

### Several datasets in one race

With `datasets`, one race evaluates several datasets in turn on the same cluster, which saves a cluster setup per dataset.
The mock embedding server and inference endpoints are set up once for the whole race.
Then, for each dataset in order, the schedule creates its index `hybfusion-<dataset>`, indexes and force-merges it, runs the calibration dump and the relevance operations, and deletes the index.
Only one dataset is loaded at a time, so the cluster needs the memory and disk of the largest dataset, not of all of them.

Every per-dataset task and operation name ends with `-<dataset>` in lower case, also when the race has a single dataset (for example `relevance-bayesian-scifact`).
Relevance results, calibration parameters and every `bayesian-eval-dump` record carry a `dataset` field.

`models`, `lexical_fields` and `relevance_ops` apply to every dataset.
A relevance operation with a `datasets` list only runs on those datasets, for operations that query fields that some datasets lack.
Example:

```json
{
  "datasets": ["SciFact", "NFCorpus", "FiQA2018"],
  "relevance_ops": [
    {"strategy": "lexical"},
    {"strategy": "bayesian"},
    {"strategy": "bayesian", "fields": ["title", "body"], "name": "relevance-bayesian-lexical", "datasets": ["SciFact", "NFCorpus"]}
  ]
}
```

A failure stops the race, so the datasets after the failing one are not evaluated.

### Parameters

This track accepts the following parameters with Rally 0.8.0+ using `--track-params`:

* `dataset`: A dataset of `registry.j2`.
* `datasets`: A list of datasets of `registry.j2`, evaluated in that order (see [Several datasets in one race](#several-datasets-in-one-race)).
  Set exactly one of `dataset` and `datasets`.
* `models` (default: `["strong"]`): Models whose vectors are indexed, one `semantic_<model>_text` field each.
* `field_vectors` (default: none): Per-field vectors to index as `"<model>.<field>"`, for example `["strong.title", "strong.parameters"]` (see [Per-field vectors](#per-field-vectors)).
  Every dataset must have vectors for every model.
* `lexical_fields` (default: each dataset's `lexical_fields`): Fields that strategies query by default.
* `data_dir` (default: `~/.rally/benchmarks/data`): Rally data directory holding the dataset bundles.
* `base_url` (default: none): Bucket path to download `documents.json.zst` from, as `<base_url>/<dataset>/documents.json.zst`.
  The other bundle files are not downloaded.
* `number_of_shards` (default: 1)
* `number_of_replicas` (default: 0)
* `mock_embedding_host` (default: `auto`): Address at which Elasticsearch reaches the mock embedding server.
* `mock_embedding_port` (default: 18080): Port of the mock embedding server.
* `initial_indexing_bulk_size` (default: 200)
* `initial_indexing_bulk_indexing_clients` (default: 5)
* `initial_indexing_bulk_warmup` (default: 0)
* `initial_indexing_ingest_percentage` (default: 100)
* `force_merge_max_num_segments` (default: 1)
* `bayesian_estimate_wait_retries` (default: 360): Number of 5 second polls while waiting for bayesian BM25 parameters.
* `bayesian_estimate_settle_seconds` (default: 0): Seconds to sleep after the bayesian wait step succeeds.
  The wait step already covers the estimate of the final force-merged segment, so this is only a fallback.
* `vector_index_type` (default: each model's `index_type` in `registry.j2`): `dense_vector` index type of every semantic field, for example `flat` for exact kNN.
* `relevance_size` (default: 100): Number of hits retrieved per query.
* `relevance_concurrency` (default: 8): Number of a dataset's queries in flight at once in each relevance task.
  Results don't depend on it, because hits are collected per query.
* `relevance_ops`: List of strategy configurations to evaluate.
  Each entry needs `strategy` and accepts `model`, `fields`, `field` (`semantic`), `rank_window_size`, `rank_constant` (`rrf`), `normalizer` (`linear`), `name` and `datasets`.
  The task name is `name`, or one built from the strategy and its options, followed by `-<dataset>`.
  Default:
  ```json
  [
    {"strategy": "lexical"},
    {"strategy": "semantic"},
    {"strategy": "bayesian"},
    {"strategy": "linear_type"},
    {"strategy": "rrf", "rank_constant": 60, "rank_window_size": 100},
    {"strategy": "linear", "normalizer": "minmax", "rank_window_size": 100},
    {"strategy": "linear_dfs"}
  ]
  ```
* `bayesian_calibration_dump` (default: `false`): Whether to run `dump-bayesian-calibration` before the relevance operations.
  It can take longer than all the relevance operations together, since it runs a query per calibration field for every evaluated query.
  `bayesian_calibration_fields`, `bayesian_candidate_scores` and `bayesian_candidate_depths` only apply when it is `true`.
* `bayesian_calibration_fields` (default: the lexical fields and every semantic field, per-field vectors included): Fields whose bayesian calibration is recorded, one at a time.
* `bayesian_candidate_scores` (default: `true`): Whether `dump-bayesian-calibration` also records every field's probability for each query's candidates.
* `bayesian_candidate_depths` (default: 1000 for lexical and 100 for semantic fields): Number of each field's top hits that become candidates.
  Fields not listed use `relevance_size`.
* `bayesian_estimator_debug_logging` (default: `true`): Whether to set the `org.elasticsearch.index.shard.BayesianBM25ShardEstimator` logger to `DEBUG` before indexing, so that the Elasticsearch logs show which estimates fell back to a default.
* `signals_dump` (default: `false`): Whether to run `dump-signals` before the relevance operations (see [Offline evaluation](#offline-evaluation)).
* `signals_lexical_depth` (default: 1000): Number of each lexical field's top hits that become candidates.
* `signals_dense_depth` (default: 200): Number of each model's exact nearest documents that become candidates.
* `signals_dir` (default: `~/.rally/hybfusion-signals`): Directory of the `<dataset>.npz` files.

### Per-query results and calibration data

Every relevance operation stores, next to the mean nDCG, `query_ids` and the matching `ndcg_10_per_query_json` and `ndcg_100_per_query_json` in the `meta` of its metrics documents, so strategies can be compared query by query.
The per-query nDCG lists are JSON-encoded strings, because the metrics store would map an array of 128 or more floats as a `dense_vector` and then reject runs with a different number of queries.

The data for reliability plots goes to `rally.log`, one JSON object per line after the prefix `bayesian-eval-dump`, in the same records as `dbpedia-entity-bayesian-eval` plus a `dataset` field:

The `parameters`, `calibration-<field>` hits and `scores` records come from `dump-bayesian-calibration`, so only with `bayesian_calibration_dump: true`.
The fused hits of the `bayesian` relevance operations are logged either way.

* `"kind": "parameters"`: the `alpha`, `beta` and `baseRate` of each field and shard, read from a `_validate/query` explanation of a single-field bayesian `multi_match`.
* `"kind": "hits"` with `"op": "calibration-<field>"`: each evaluated query's top `relevance_size` hits of a single-field bayesian `multi_match`, as `[id, score]` pairs.
* `"kind": "scores"` (with `bayesian_candidate_scores`): for each query, every field's probability for each candidate, so that fusion can be replayed offline.
* `"kind": "hits"` with the operation name in `op`: the fused probabilities of the `bayesian` relevance operations.

### Offline evaluation

`tools/fusion_lab.py` scores fusion methods in Python on cached signals, so an idea can be judged before it is implemented.
The cache comes from the `dump-signals` operation, which the `signals` config of `tools/track_params.py` enables:

```
python tools/local_eval.py signals --config signals            # NFCorpus, SciFact and ArguAna, all four models
PYTHONPATH=~/.rally/libs python3 tools/fusion_lab.py --baseline linear_type
```

For each query, `dump-signals` writes the union of each lexical field's top hits and each model's exact nearest documents to `<signals_dir>/<dataset>.npz`.
Each candidate gets its raw BM25 score per lexical field and its dot product with each model's query vector.
The document vectors are rounded to bfloat16 first, because `semantic_text` stores float embeddings that way.
The file also holds what the fused strategies need: each field's idf mass for the `linear` type, the mean corpus score that the `fused` normalizer subtracts, the bayesian parameters and the linear vector anchors.

A fusion is a function of one query's signals and a model that returns a score per candidate.
The built-in ones replicate the track's strategies at `relevance_size` 100; add an idea in a module with a `FUSIONS` dict and pass it with `--module`.
`--check <label>` compares per query with a `tools/local_eval.py` run of the same Elasticsearch build.
On the three local datasets, `lexical`, `semantic`, `linear-minmax` and `linear_dfs` match Elasticsearch on every query, and `linear_type` nearly so.
`rrf` differs on queries whose lexical top hits contain tied scores, which Elasticsearch orders by internal document ID.
`bayesian` differs by about as much as two Elasticsearch runs do, since its parameters are sampled from the index.

### License

The datasets come from [BEIR](https://github.com/beir-cellar/beir) through [MTEB](https://huggingface.co/mteb), each under its own license.
Check the licenses of the datasets and embedding models before hosting the bundles publicly.
