"""Score a design file: `python -m gauge.score solutions/<name>.json [more.json ...]`.

A design file is JSON:

    {"author": "who", "method": "one line", "gauges": [{"site": 12, "grade": "A"}, ...]}

Prints one JSON result per file. Exit code 0 when every file is feasible, 1 otherwise.
"""
from __future__ import annotations

import json
import sys

from .model import Model


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    model = Model.load()
    ok = True
    for path in argv:
        with open(path) as fh:
            design = json.load(fh)
        gauges = [(g["site"], g["grade"]) for g in design["gauges"]]
        result = model.evaluate(gauges)
        result = {"file": path, "author": design.get("author"), "method": design.get("method"), **result}
        print(json.dumps(result))
        ok = ok and result["feasible"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
