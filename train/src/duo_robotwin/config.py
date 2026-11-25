"""Read a RoboTwin recipe or export it for a native trainer or simulator."""
import argparse
import json
from pathlib import Path
import sys
import sysconfig
from tempfile import TemporaryDirectory


def default_path():
    checkout = Path(__file__).resolve().parents[2] / "configs/robotwin.json"
    if checkout.is_file():
        return checkout
    return Path(sysconfig.get_path("data")) / "share/duo-training/configs/robotwin.json"


def load_config(path=None):
    return json.loads((Path(path) if path else default_path()).read_text())


def clean_episode_ids(config):
    clean = config["clean_training"]
    return [
        task * clean["episode_stride"] + episode
        for task in range(len(config["protocol"]["tasks"]))
        for episode in range(clean["episodes_per_task"])
    ]


def recipe(section, path=None):
    config = load_config(path)
    family, *keys = section.split(".")
    value = config[family]
    if family == "lilawam" and len(keys) == 1 and keys[0] in value["model_variants"]:
        native = value["shared"]
        native["model"].update(value["model_variants"][keys[0]])
        return native
    for key in keys:
        value = value[key]
    if family in ("smolvla", "pi05") and len(keys) == 1:
        value["dataset"]["episodes"] = clean_episode_ids(config)
    return value


def run_native(main, section):
    """Supply the bench recipe on a fresh run. LeRobot owns checkpoint resume and CLI overrides."""
    if any(arg.split("=", 1)[0] in ("--config_path", "-h", "--help") for arg in sys.argv[1:]):
        return main()
    with TemporaryDirectory() as temp:
        path = Path(temp) / "train_config.json"
        path.write_text(json.dumps(recipe(section)))
        option = f"--config_path={path}"
        sys.argv.insert(1, option)
        try:
            return main()
        finally:
            sys.argv.remove(option)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", help="Recipe name, for example smolvla.baseline or lilawam.duo")
    args = parser.parse_args()
    try:
        print(json.dumps(recipe(args.section), indent=2))
    except KeyError as exc:
        parser.error(f"unknown recipe {args.section!r} (missing {exc.args[0]!r})")
