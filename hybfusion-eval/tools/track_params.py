"""
Writes the track params of a benchmark config, one subcommand per config.

Usage:
    python tools/track_params.py <config> --datasets <dataset>... [config args] > params.json
    python tools/track_params.py <config> --help

To add a config, write an add_arguments(parser) function for its args and a params(args) function returning its track
params (without "datasets" and "number_of_shards", which every config takes), then register both in CONFIGS with the config's default datasets
(None to make --datasets required).
The first line of params' docstring is the config's summary in --help.
"""

import argparse
import inspect
import json

# The fused strategies of the track's default relevance_ops, with their settings
STRATEGIES = {
    "semantic": {},
    "bayesian": {},
    "linear_type": {},
    "rrf": {"rank_constant": 60, "rank_window_size": 100},
    "linear": {"normalizer": "minmax", "rank_window_size": 100},
    "linear_dfs": {},
}


def strategy_ops(model, strategies):
    """
    One op per strategy with "model" set, so its fused fields default to the lexical fields plus
    semantic_<model>_text and its name ends with -<model>.
    """
    return [{"strategy": strategy, **STRATEGIES[strategy], "model": model} for strategy in strategies]


def lexical_dense_arguments(parser):
    parser.add_argument("--models", nargs="+", required=True, help="Models to index and fuse, one at a time")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES), help="Default: all")
    parser.add_argument(
        "--lexical-fields", nargs="+", default=["text"],
        help="Default: text. 'registry' queries each dataset's registry lexical_fields, every text field equally weighted",
    )


def lexical_dense_params(args):
    """
    Lexical + dense baseline.

    Each model fused with BM25 over the lexical fields (by default "text", title + " " + body), one op per strategy and
    model, plus one lexical op. With --lexical-fields registry, each dataset's own lexical fields (the "Multiple lexical
    fields" baseline).
    """
    ops = [{"strategy": "lexical"}]
    for model in args.models:
        ops.extend(strategy_ops(model, args.strategies))
    params = {"models": args.models, "relevance_ops": ops}
    if args.lexical_fields != ["registry"]:
        # Left out, the track falls back to each dataset's registry lexical_fields
        params["lexical_fields"] = args.lexical_fields
    return params


def text_all_arguments(parser):
    parser.add_argument("--models", nargs="+", required=True, help="Models to index and fuse, one at a time")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES), help="Default: all")


def text_all_params(args):
    """
    Everything in one field.

    BM25 over text_all (the fields of each dataset's text_all_fields, copied into one field) fused with each model's vectors of
    text_all, one op per strategy and model, plus one lexical op. Op names match the lexical-dense config's, so the two line up
    per strategy and model.
    """
    ops = [{"strategy": "lexical"}]
    for model in args.models:
        semantic = f"semantic_{model}_text_all"
        for op in strategy_ops(model, args.strategies):
            op["name"] = relevance_op_name(op)
            if op["strategy"] == "semantic":
                op["field"] = semantic
            else:
                op["fields"] = ["text_all", semantic]
            ops.append(op)
    return {
        "models": args.models,
        "lexical_fields": ["text_all"],
        "field_vectors": [f"{model}.text_all" for model in args.models],
        "relevance_ops": ops,
    }


def relevance_op_name(op):
    """The name the track gives an op without "name" (relevance_op_name in track.py), without the dataset suffix."""
    name = "relevance-" + op["strategy"]
    for key in ("rank_constant", "normalizer", "model", "field"):
        if key in op:
            name += f"-{op[key]}"
    return name


def local_arguments(parser):
    parser.add_argument("--model", default="strong", help="Model to index and fuse. Default: strong")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES), help="Default: all")
    parser.add_argument("--lexical-fields", nargs="+", default=["text"], help="Default: text")
    parser.add_argument(
        "--vector-index-type", default="flat",
        help="dense_vector index type. Default: flat, exact kNN, so that repeated runs give the same results",
    )


def local_params(args):
    """
    Local evaluation in 10 to 15 minutes.

    One model fused with BM25 over the lexical fields on a few small datasets, one op per strategy plus one lexical op.
    Vectors are searched exactly by default: approximate kNN on an index built from a different document order changes
    results by up to 0.02 nDCG@10 between identical runs. Used by tools/local_eval.py.
    """
    ops = [{"strategy": "lexical"}, *strategy_ops(args.model, args.strategies)]
    return {
        "models": [args.model],
        "lexical_fields": args.lexical_fields,
        "vector_index_type": args.vector_index_type,
        "relevance_ops": ops,
    }


def signals_arguments(parser):
    parser.add_argument(
        "--models", nargs="+", default=["small", "strong", "strong_trunc", "large"], help="Default: small strong strong_trunc large"
    )
    parser.add_argument("--lexical-fields", nargs="+", default=["text"], help="Default: text")
    parser.add_argument("--vector-index-type", default="flat", help="dense_vector index type. Default: flat")
    parser.add_argument("--lexical-depth", type=int, default=1000, help="Candidates per lexical field. Default: 1000")
    parser.add_argument("--dense-depth", type=int, default=200, help="Exact nearest documents per model. Default: 200")
    parser.add_argument("--signals-dir", default="~/.rally/hybfusion-signals", help="Default: ~/.rally/hybfusion-signals")


def signals_params(args):
    """
    Signal cache for offline evaluation with tools/fusion_lab.py.

    Indexes the models, runs the lexical op and writes every query's candidates with their raw BM25 and dense scores, plus
    the statistics the fused strategies use, to <signals-dir>/<dataset>.npz (the track's dump-signals operation).
    """
    return {
        "models": args.models,
        "lexical_fields": args.lexical_fields,
        "vector_index_type": args.vector_index_type,
        "relevance_ops": [{"strategy": "lexical"}],
        "signals_dump": True,
        "signals_lexical_depth": args.lexical_depth,
        "signals_dense_depth": args.dense_depth,
        "signals_dir": args.signals_dir,
    }


# name: (add_arguments, params, default datasets or None)
CONFIGS = {
    "lexical-dense": (lexical_dense_arguments, lexical_dense_params, None),
    "text-all": (text_all_arguments, text_all_params, ["STaRKPrime", "STaRKMag", "STaRKAmazon", "ToolRet"]),
    "local": (local_arguments, local_params, ["NFCorpus", "SciFact", "ArguAna"]),
    "signals": (signals_arguments, signals_params, ["NFCorpus", "SciFact", "ArguAna"]),
}


def track_params(argv=None):
    """Parses a config and its args (sys.argv when None) and returns its track params."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="config", required=True)
    for name, (add_arguments, params, default_datasets) in CONFIGS.items():
        subparser = subparsers.add_parser(
            name, help=inspect.getdoc(params).split("\n")[0], description=inspect.getdoc(params),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        subparser.add_argument(
            "--datasets", nargs="+", required=default_datasets is None, default=default_datasets,
            help="Registry datasets, evaluated in this order" + (f". Default: {' '.join(default_datasets)}" if default_datasets else ""),
        )
        subparser.add_argument(
            "--number-of-shards", type=int, default=1, help="Primary shards of every dataset's index. Default: 1",
        )
        add_arguments(subparser)
        subparser.set_defaults(params=params)
    args = parser.parse_args(argv)
    return {"datasets": args.datasets, "number_of_shards": args.number_of_shards, **args.params(args)}


def main():
    print(json.dumps(track_params(), indent=2))


if __name__ == "__main__":
    main()
