"""What each depth's requests get when a batch mixes depths: ``python -m simpleloop.bench text speed depth-sched``.

A thin wrapper over the benchmark framework (``simpleloop/bench/text/depth_sched.py``): the same arguments, output and
result files; ``--help`` lists the arguments.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simpleloop.bench.text.depth_sched import main  # noqa: E402

if __name__ == "__main__":  # (SGLang's spawned scheduler re-imports the main module: nothing runs on import)
    main()
