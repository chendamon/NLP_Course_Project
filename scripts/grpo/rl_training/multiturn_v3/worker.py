"""Install the new executable environment in this dedicated torchrun process only."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "multiturn_v2"), str(HERE.parents[1] / "rl_data/multiturn_v3_src")]
import core
import train
from world import Session
from sampling import schedule


def install():
    # Preserve the historical train.py and core.py source hashes and the original scoring methods.
    assert Session.score is core.Session.score and Session.respond is core.Session.respond
    core.Session = Session
    train.schedule = schedule


if __name__ == "__main__":
    install()
    train.main()
