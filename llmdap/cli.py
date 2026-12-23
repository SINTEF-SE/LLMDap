"""Command line.

    llmdap profile [run arguments]   fill out forms / run an evaluation (arguments as in arguments.yaml)
    llmdap settings                  show the effective settings (paths, devices, LLM backend; secrets hidden)
    llmdap setup                     download the nltk data used when reading papers
    llmdap plugins                   list the registered LLM providers, connectors and other extensions

llmdap-profile [run arguments] is the step 2 command and stays as a short form of llmdap profile.
Run arguments describe the experiment and form the cache key; settings (environment variables
LLMDAP_..., or a .env file) describe the machine. See llmdap/core/config.py and .env.example.
"""
import argparse

from llmdap.core.defaults import load_argument_template


def add_run_arguments(parser):
    """Add the run arguments of arguments.yaml to an argparse parser."""
    argument_template = load_argument_template()

    for argtype in argument_template:
        for argname in argument_template[argtype]:
            arg_info = argument_template[argtype][argname]
            if isinstance(arg_info["default"], bool):
                arg_info["action"] = argparse.BooleanOptionalAction
            else:
                arg_info["type"] = type(arg_info["default"])
            if "help" not in arg_info:
                arg_info["help"] = ""
            arg_info["help"] = "( in " + argtype + ") : " + arg_info["help"]
            parser.add_argument("--"+argname, **arg_info)
    return parser


def parse_terminal_arguments(argv=None):
    """Arguments of llmdap-profile (same as main.py in v1.0.1)."""
    parser = add_run_arguments(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    return args


def parse_app_arguments(argv=None):
    """Arguments of llmdap <command>. Returns (command, args).

    The command name is removed from args, so that the run arguments, and with them the
    argstring (cache key) of a run, are the same as with llmdap-profile.
    """
    from llmdap import __version__

    parser = argparse.ArgumentParser(prog="llmdap", description="LLMDap: LLM-based metadata profiler")
    parser.add_argument("--version", action="version", version=f"llmdap {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    add_run_arguments(commands.add_parser(
        "profile", help="fill out forms or run an evaluation (run arguments as in arguments.yaml)"))
    commands.add_parser("settings", help="show the effective settings (secrets hidden)")
    commands.add_parser("setup", help="download the nltk data used when reading papers")
    commands.add_parser("plugins", help="list the registered LLM providers, connectors and other extensions")
    args = parser.parse_args(argv)
    command = args.command
    del args.command
    return command, args


def run_profile(args):
    # imported here, so that `llmdap settings` and `llmdap --help` do not load torch and the models
    from llmdap.core.load_modules import load_modules
    from llmdap.core.run_modules import FormFillingIterator

    prepared_kwargs = load_modules(args)
    FormFillingIterator(args, **prepared_kwargs)()


def main(argv=None):
    """llmdap-profile"""
    run_profile(parse_terminal_arguments(argv))


def app_main(argv=None):
    """llmdap"""
    command, args = parse_app_arguments(argv)
    if command == "profile":
        run_profile(args)
    elif command == "settings":
        from llmdap.core.config import describe_settings
        print(describe_settings())
    elif command == "setup":
        from llmdap.core.config import ensure_nltk_data
        ensure_nltk_data()
        print("nltk data present")
    elif command == "plugins":
        print(describe_plugins())


def describe_plugins() -> str:
    from llmdap.core.registry import ALL

    lines = []
    for key, registry in ALL.items():
        lines.append(f"{key} (entry-point group {registry.group}):")
        names = registry.names()
        lines += [f"  {name}  [{registry.origin(name)}]" for name in names] or ["  (none yet)"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
