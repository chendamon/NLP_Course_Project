"""Offline smoke check of the six synthetic v4 tasks, without weights or BFCL."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "rl_data/multiturn_v4_src"))
from build_v4 import MODES, make
from environment import Session


def main():
    for mode in MODES:
        task, reference = make("rl", 0, mode)
        # Replay executes decoded actions. No model prompt or tokenizer is needed.
        episode = Session(task, None)
        for turn in reference["turns"]:
            for response in turn:
                episode.respond(response)
        if not episode.success or episode.score() != 1 or len(episode.log) != task["budget"]:
            raise RuntimeError(f"{mode}: reference replay failed ({episode.failure})")
        stopped = Session(task, None)
        stopped.respond("Completed.")
        if not stopped.done or stopped.success:
            raise RuntimeError(f"{mode}: premature stop was accepted")
        print(f"{mode:18} {len(episode.log)} calls, success; premature stop rejected")
        if mode == "serial":
            print(task["turns"][0]["user"])
            for step in episode.log:
                print(" ", step["call"], "->", step["result"])


if __name__ == "__main__":
    main()
