import argparse

from llmdap.core.load_modules import load_modules
from llmdap.core.run_modules import FormFillingIterator
from llmdap.core.defaults import load_argument_template


def parse_terminal_arguments():

    argument_template = load_argument_template()

    parser = argparse.ArgumentParser()

    for argtype in argument_template:
        for argname in argument_template[argtype]:
            arg_info = argument_template[argtype][argname]
            if type(arg_info["default"]) == bool:
                arg_info["action"] = argparse.BooleanOptionalAction
            else:
                arg_info["type"] = type(arg_info["default"])
            if not "help" in arg_info:
                arg_info["help"] = ""
            arg_info["help"] = "( in " + argtype + ") : " + arg_info["help"]
            parser.add_argument("--"+argname, **arg_info)
    args = parser.parse_args()
    return args

def main():
    args = parse_terminal_arguments()
    prepared_kwargs = load_modules(args)
    FormFillingIterator(args, **prepared_kwargs)()


if __name__ == "__main__":
    main()
