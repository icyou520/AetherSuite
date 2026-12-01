"""Subprocess entry: python worker.py <json args>. Prints PROGRESS / LOG / DONE / ERROR lines."""

import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    args = json.loads(sys.argv[1])
    for p in args.pop("sys_path", []):
        sys.path.insert(0, p)
    from engine import pipeline

    def progress(stage, i, n):
        print(f"PROGRESS {stage} {i} {n}", flush=True)

    def log(msg):
        print(f"LOG {msg}", flush=True)

    try:
        meta = pipeline.run(progress=progress, log=log, **args)
        print("DONE " + json.dumps(meta), flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"ERROR {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
