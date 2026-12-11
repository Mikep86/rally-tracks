"""
Writes the track params of a benchmark config, one subcommand per config.

Usage:
    python tools/track_params.py <config> --datasets <dataset>... [config args] > params.json
    python tools/track_params.py <config> --help

To add a config, write an add_arguments(parser) function for its args and a params(args) function returning its track
params (without "datasets", which every config takes), then register both in CONFIGS.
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
    parser.add_argument("--lexical-fields", nargs="+", default=["text"], help="Default: text")


def lexical_dense_params(args):
    """
    Lexical + dense baseline.

    Each model fused with BM25 over the lexical fields (by default "text", title + " " + body), one op per strategy and
    model, plus one lexical op.
    """
    ops = [{"strategy": "lexical"}]
    for model in args.models:
        ops.extend(strategy_ops(model, args.strategies))
    return {"models": args.models, "lexical_fields": args.lexical_fields, "relevance_ops": ops}


CONFIGS = {
    "lexical-dense": (lexical_dense_arguments, lexical_dense_params),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="config", required=True)
    for name, (add_arguments, params) in CONFIGS.items():
        subparser = subparsers.add_parser(
            name, help=inspect.getdoc(params).split("\n")[0], description=inspect.getdoc(params),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        subparser.add_argument("--datasets", nargs="+", required=True, help="Registry datasets, evaluated in this order")
        add_arguments(subparser)
        subparser.set_defaults(params=params)
    args = parser.parse_args()

    print(json.dumps({"datasets": args.datasets, **args.params(args)}, indent=2))


if __name__ == "__main__":
    main()
