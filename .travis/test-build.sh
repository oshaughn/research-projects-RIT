#!/bin/bash
# Build the synthetic event's DAG without submitting it or querying datafind.
set -eu

export RIFT_LOWLATENCY=True
export SINGULARITY_RIFT_IMAGE=foo
export SINGULARITY_BASE_EXE_DIR=/usr/bin/

ini="$PWD/.travis/ref_ini/GW150914.ini"
rundir="$PWD/test_build_pipe"
inputs=$(mktemp -d "$PWD/test_build_frames.XXXXXXXX")

# The reference ini requests OSG frame transfer. Exercise the real cropper
# with zero strain covering the analysis window plus its one-second padding.
python - "$ini" "$inputs" <<'PY'
import ast
import configparser
import math
from pathlib import Path
import sys

import numpy as np
from gwpy.timeseries import TimeSeries

ini = configparser.ConfigParser()
with open(sys.argv[1]) as source:
    ini.read_file(source)
inputs = Path(sys.argv[2])
channels = ast.literal_eval(ini["data"]["channels"])
event = ini.getfloat("rift-pseudo-pipe", "event-time")
seglen = ini.getint("engine", "seglen")
rate = ini.getint("engine", "srate")
start = math.floor(event) - seglen - 2
duration = 2 * seglen + 4
with (inputs / "frames.cache").open("w") as cache:
    for ifo in ast.literal_eval(ini["analysis"]["ifos"]):
        channel = channels[ifo]
        path = inputs / f"{ifo[0]}-TEST-{start}-{duration}.gwf"
        strain = TimeSeries(np.zeros(rate * duration), t0=start, sample_rate=rate,
                            name=channel, channel=channel)
        strain.write(str(path))
        print(ifo[0], "TEST", start, duration, path.as_uri(), file=cache)
PY

util_RIFT_pseudo_pipe.py --use-ini "$ini" --use-coinc "$PWD/.travis/ref_ini/coinc.xml" \
    --use-rundir "$rundir" --fake-data-cache "$inputs/frames.cache"

# The DAG builder's exit code is not always propagated by pseudo_pipe.
grep -q '^JOB ' "$rundir/marginalize_intrinsic_parameters_BasicIterationWorkflow.dag"
test -s "$rundir/ILE.sub"
for ifo in H1 L1; do
    grep -q "^$ifo .*frames_dir/" "$rundir/local.cache"
done
