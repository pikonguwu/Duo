"""Train native SmolVLA with the archived two-part learning-rate schedule."""
import smolvla_resume_schedule  # archived 75k checkpoints use this registry name
from lerobot.scripts.lerobot_train import main
from lerobot_policy_smolvla_duo.training100k import Baseline100kSchedulerConfig  # register scheduler


if __name__ == "__main__":
    from duo_robotwin.config import run_native

    run_native(main, "smolvla.baseline")
