"""Default run arguments, read from the arguments.yaml shipped with the package.

v1.0.1 read arguments.yaml from the current folder, so it only ran from inside profiler/.
Run arguments describe an experiment; machine settings (paths, devices, keys) are in
llmdap/core/config.py.
"""
from importlib.resources import files

import yaml


def load_argument_template() -> dict:
    with files("llmdap").joinpath("arguments.yaml").open("r") as f:
        return yaml.safe_load(f)
