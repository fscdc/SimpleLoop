"""Launch the HTTP server.

    python -m simpleloop.launch_server --model-path MODEL_DIR [--host 127.0.0.1] [--port 30000] ...

Every field of ``ServerArgs`` (the engine: docs/reference/server_args.md) and of ``HttpArgs``
(the launcher's own) is a flag, generated from the two dataclasses: ``max_running_requests``
is ``--max-running-requests``. Boolean fields are switches (``--disable-radix-cache``,
``--no-speculative-lflash-adaptive``); fields whose default is ``None`` keep it unless the
flag is given, and a field with a value that may be ``None`` takes the word
``None`` (``--stage-boundaries None``; a switch takes no value).
"""

from __future__ import annotations

import argparse
import dataclasses
import types
import typing

from simpleloop.config.server_args import ServerArgs
from simpleloop.entrypoints.http_server import HttpArgs, serve


def _base_type(tp):
    """The value type of a field annotation: ``int | None`` -> int."""
    if typing.get_origin(tp) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return args[0] if len(args) == 1 else str
    return tp


def _or_none(tp):
    """A flag's value type for a field that may be ``None``: the word ``None``, else a ``tp``."""
    def parse(s: str):
        return None if s == "None" else tp(s)

    parse.__name__ = tp.__name__  # (argparse names the type in its errors)
    return parse


def add_dataclass_arguments(parser: argparse.ArgumentParser, cls, group: str, given_only: bool = False) -> None:
    """``given_only``: no defaults (a parse then holds only the flags on the command line)."""
    g = parser.add_argument_group(group)
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        flag = "--" + f.name.replace("_", "-")
        tp = _base_type(hints[f.name])
        optional = type(None) in typing.get_args(hints[f.name])
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        default = argparse.SUPPRESS if given_only else None if required else f.default
        required = required and not given_only
        if tp is bool:
            g.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=default,
                           help=f"(default: {default})")
        else:
            g.add_argument(flag, dest=f.name, type=_or_none(tp) if optional else tp, default=default, required=required,
                           help="(required)" if required else f"(default: {default})")


def build_parser(given_only: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m simpleloop.launch_server", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataclass_arguments(p, HttpArgs, "HTTP server", given_only)
    add_dataclass_arguments(p, ServerArgs, "engine (ServerArgs)", given_only)
    return p


def parse_args(argv: list[str] | None = None) -> tuple[ServerArgs, HttpArgs]:
    ns = vars(build_parser().parse_args(argv))
    http = HttpArgs(**{f.name: ns[f.name] for f in dataclasses.fields(HttpArgs)})
    server = ServerArgs(**{f.name: ns[f.name] for f in dataclasses.fields(ServerArgs)})
    # the flags given: settings a search chose for this machine (tuning/tuned.py) fill the others only
    server._explicit = frozenset(vars(build_parser(given_only=True).parse_args(argv)))
    return server, http


def main(argv: list[str] | None = None) -> None:
    server_args, http_args = parse_args(argv)
    serve(server_args, http_args)


if __name__ == "__main__":
    main()
