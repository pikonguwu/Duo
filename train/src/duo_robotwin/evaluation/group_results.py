"""Aggregate the recorded FLOWER and FLOWER-Duo counts by motion group."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


def summarize(path):
    totals = defaultdict(lambda: [0, 0, 0, 0])
    seen = set()
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            task_key = row["setting"], row["task"]
            if task_key in seen:
                raise ValueError(f"Duplicate task and setting: {task_key}")
            seen.add(task_key)
            episodes = int(row["episodes_per_policy"])
            base, duo = int(row["flower_successes"]), int(row["duo_successes"])
            if episodes <= 0 or not (0 <= base <= episodes and 0 <= duo <= episodes):
                raise ValueError(f"Invalid success or episode counts: {task_key}")
            counts = totals[row["setting"], row["group"]]
            for i, count in enumerate((1, episodes, base, duo)):
                counts[i] += count

    for (setting, group), (tasks, episodes, base, duo) in sorted(totals.items()):
        yield (setting, group, tasks, episodes, f"{100 * base / episodes:.2f}",
               f"{100 * duo / episodes:.2f}", f"{100 * (duo - base) / episodes:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="Per-task counts in the flower_by_task.csv format")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("setting", "group", "tasks", "episodes_per_policy", "flower_percent",
                     "duo_percent", "delta_percentage_points"))
    writer.writerows(summarize(args.counts))
