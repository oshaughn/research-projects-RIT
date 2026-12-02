# Copyright (C) 2013  Evan Ochsner
#
# This program is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation; either version 2 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General
# Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

"""
Backend-neutral workflow / DAG utilities for RIFT.

This module is a re-implementation of ``RIFT.misc.dag_utils`` whose original
form was tied directly to ``glue.pipeline`` (a piece of LIGO/glue infrastructure
that is fragile to install and not always available -- particularly on macOS).

Architecture
============

The module separates three concerns:

1. **A backend-neutral workflow data model** -- :class:`_GenericJob`,
   :class:`_GenericNode`, :class:`_GenericDAG`, :class:`_GenericManJob`.  These
   are *plain data containers*: they record the executable, arguments,
   resource requests, environment, files, queue count, dependencies, etc.
   They expose the historical ``glue.pipeline.CondorDAGJob`` API
   (``add_opt``, ``add_arg``, ``add_condor_cmd``, ``set_sub_file``,
   ``write_sub_file``, ...) as a *facade* on top of that data model, so
   existing RIFT code keeps working.  The underlying state is fully generic;
   nothing about it presupposes Condor.

2. **A pluggable backend layer** -- :class:`WorkflowBackend` is an abstract
   base class.  Each backend implements ``emit_job(job, path)`` (turn a
   :class:`_GenericJob` into a per-system submit description) and
   ``emit_dag(dag, path)`` (turn a :class:`_GenericDAG` into a per-system
   workflow driver).  Three backends ship with this module:

   - :class:`HTCondorBackend` -- modern HTCondor python bindings
     (``htcondor.Submit``).  Emits ``.sub`` files and a HTCondor DAGMan
     ``.dag`` file.
   - :class:`GluePipelineBackend` -- legacy ``glue.pipeline``-based fallback,
     useful where the htcondor python bindings are not available (e.g. some
     macOS installs).  Translates the generic job spec into ``glue.pipeline``
     calls at emit time.
   - :class:`SlurmBackend` -- emits ``.sbatch`` scripts plus a shell driver
     script that submits the jobs in dependency order (using
     ``sbatch --dependency=afterok:JOBID``).

3. **A backend registry** -- :func:`register_backend`, :func:`set_backend`,
   :func:`get_backend`.  Backends are looked up by name.  New backends can be
   registered by user code without touching this module.

Backend selection
=================

At import time this module performs an *auto-detection*: it tries the
HTCondor python bindings first, then ``glue.pipeline``.  Slurm is never
auto-selected because no reliable purely-pythonic test for "we are on a Slurm
cluster" exists; pick it explicitly.

The active backend can be controlled in three ways, in order of precedence:

1. Calling :func:`set_backend("name")` from python.
2. The ``RIFT_DAG_BACKEND`` environment variable.  Recognised values:
   ``htcondor``, ``glue``, ``slurm``, ``auto`` (default).
3. Auto-detection (above).

Custom backends
===============

To add a new execution-system backend (e.g. PBS/Torque, LSF, Kubernetes, ...)::

    from RIFT.misc.dag_utils_generic import (
        WorkflowBackend, register_backend, set_backend
    )

    class PBSBackend(WorkflowBackend):
        name = "pbs"

        def emit_job(self, job, path):
            ...

        def emit_dag(self, dag, path):
            ...

    register_backend(PBSBackend())
    set_backend("pbs")

Public API
==========

For consumers of this module, the public surface is:

- The factories ``CondorDAGJob``, ``CondorDAG``, ``CondorDAGNode``,
  ``CondorDAGManJob`` (named for historical reasons; they return the
  backend-neutral wrappers).  A ``pipeline`` namespace exposes the same four
  factories so code that previously did ``from glue import pipeline`` can do
  ``from RIFT.misc.dag_utils_generic import pipeline`` instead.
- All the ``write_*_sub`` helpers (``write_CIP_sub``, ``write_ILE_sub_simple``,
  ``write_consolidate_sub_simple``, ...) ported verbatim from the original
  ``dag_utils.py``.  Because they are written against the facade API, they
  work under any backend.
- The utility helpers ``which``, ``mkdir``, ``quote_arguments``,
  ``safely_quote_arg_str``, ``bilby_ish_string_to_dict``,
  ``build_resolved_env``.
"""

import os
import re
import sys
import abc
import shlex
from time import time
from hashlib import md5

import shutil
import shlex

import numpy as np
from RIFT.misc.argument_quoting import _double_up_quotes, quote_arguments, safely_quote_arg_str
import configparser

# Container family manifest support (Feature: multi-architecture container
# deployment).  Import-guarded so that plain single-.sif runs never require
# pyyaml; only an actual .yaml/.yml manifest exercises this path.
try:
    from RIFT.misc.container_manifest import (
        is_container_manifest,
        load_container_manifest,
        build_singularity_image_expr,
        build_transfer_input_expr,
        build_require_gpus_floor,
        build_container_image_select,
        build_capability_defined_requirement,
        build_fallback_single_image,
        build_runtime_selection_wrapper,
        has_ile_profiles,
        build_request_memory_expr,
        build_ile_exe_expr,
        build_profile_label_expr,
        ContainerManifestError,
    )
    _HAVE_CONTAINER_MANIFEST = True
except ImportError:
    _HAVE_CONTAINER_MANIFEST = False

    def is_container_manifest(value):
        # Without the helper module available, never treat a value as a manifest.
        return False

__author__ = (
    "Evan Ochsner <evano@gravity.phys.uwm.edu>, "
    "Chris Pankow <pankow@gravity.phys.uwm.edu>"
)


# ===========================================================================
# Utility helpers
# ===========================================================================

# getenv=True deprecated, will need workaround to explicitly pull extra environment variables.
# Default to '*' (all env, the modern condor form) to match dag_utils.py: a literal
# `getenv = True` is rejected by schedds with SUBMIT_ALLOW_GETENV=false (e.g. CIT) and
# aborts the DAG.  Override with RIFT_GETENV / RIFT_GETENV_OSG.
default_getenv_value = '*'
default_getenv_osg_value = '*'
if 'RIFT_GETENV' in os.environ:
    default_getenv_value = os.environ['RIFT_GETENV']
if 'RIFT_GETENV_OSG' in os.environ:
    default_getenv_osg_value = os.environ['RIFT_GETENV_OSG']


def is_exe(fpath):
    return os.path.exists(fpath) and os.access(fpath, os.X_OK)


def which(program):
    fpath, fname = os.path.split(program)
    if fpath:
        if is_exe(program):
            return program
    else:
        for path in os.environ["PATH"].split(os.pathsep):
            exe_file = os.path.join(path, program)
            if is_exe(exe_file):
                return exe_file
    return None


# ----------------------------------------------------------------------------
# Multi-GPU ILE fan-out  (see the matching block in dag_utils.py for details)
#
# A single ILE "batchmode" invocation processes the contiguous intrinsic-grid
# range [--event, --event+--n-events-to-analyze) serially on ONE GPU.  On nodes
# where several GPUs are reserved, the others sit idle.  The launcher below
# splits that range into N disjoint shards run concurrently -- one per GPU --
# each pinned with CUDA_VISIBLE_DEVICES and given a distinct --output-file
# prefix (downstream collection globs CME*.dat / EXTR*, so distinct shard names
# are harmless; de-duplication is by parameter value, not filename).
#
# Controlled at job runtime by RIFT_ILE_GPU_FANOUT (propagated via getenv=*RIFT*):
#     unset / "0" / "1"  -> no fan-out, exec the binary unchanged (no overhead)
#     "auto"             -> one shard per visible GPU (CUDA_VISIBLE_DEVICES, else
#                           nvidia-smi); for a whole node reserved with request_GPUs=1
#     <int N>            -> up to N shards (capped by #GPUs and #points); pair
#                           with request_GPUs=N so HTCondor assigns N devices.
# ----------------------------------------------------------------------------
ILE_MULTIGPU_LAUNCHER_PY = r'''
import os, sys, subprocess
def _val(argv, names):
    v=None
    for i,a in enumerate(argv):
        for nm in names:
            if a==nm and i+1<len(argv): v=argv[i+1]
            elif a.startswith(nm+"="): v=a.split("=",1)[1]
    return v
def _setopt(argv, names, new):
    out=list(argv); i=0
    while i<len(out):
        a=out[i]; hit=False
        for nm in names:
            if a==nm and i+1<len(out):
                out[i+1]=str(new); hit=True; i+=2; break
            if a.startswith(nm+"="):
                out[i]="{}={}".format(nm,new); hit=True; i+=1; break
        if not hit: i+=1
    return out
def _devices(physical=False):
    if not physical:
        cvd=os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd and cvd.strip():
            return [d.strip() for d in cvd.split(",") if d.strip()]
    try:
        out=subprocess.check_output(["nvidia-smi","-L"]).decode()
        m=len([l for l in out.splitlines() if l.strip().startswith("GPU ")])
        return [str(i) for i in range(m)] or ["0"]
    except Exception:
        return ["0"]
def _partition(start,count,n):
    base,rem=divmod(count,n); s=start; out=[]
    for i in range(n):
        c=base+(1 if i<rem else 0)
        if c>0: out.append((s,c)); s+=c
    return out
exe=sys.argv[1]; ile=sys.argv[2:]
fan=os.environ.get("RIFT_ILE_GPU_FANOUT","1").strip().lower()
event=_val(ile,["--event","-E"]); ngroup=_val(ile,["--n-events-to-analyze"])
outfile=_val(ile,["--output-file","-o"])
event=int(event) if event is not None else 0
ngroup=int(ngroup) if ngroup is not None else 1
if fan=="all":
    devs=_devices(physical=True); n=len(devs)        # ignore CVD: use every physical GPU (reserved node)
elif fan=="auto":
    devs=_devices(); n=len(devs)                      # split across exactly what condor granted
elif fan in ("","0","1","single","off"):
    devs=_devices(); n=1
else:
    devs=_devices()
    try: n=int(fan)
    except ValueError: n=1
n=max(1,min(n,len(devs),ngroup))
if n<=1 or outfile is None:
    os.execvp(exe,[exe]+ile)
procs=[]
for i,(cs,cc) in enumerate(_partition(event,ngroup,n)):
    dev=devs[i%len(devs)]
    a=_setopt(ile,["--event","-E"],cs)
    a=_setopt(a,["--n-events-to-analyze"],cc)
    a=_setopt(a,["--output-file","-o"],"{}.gpu{}".format(outfile,dev))
    env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]=str(dev)
    sys.stderr.write("[rift_ile_multigpu] shard {} GPU {} events [{},{}) -> {}.gpu{}\n".format(i,dev,cs,cs+cc,outfile,dev))
    procs.append(subprocess.Popen([exe]+a,env=env))
rc=0
for p in procs:
    r=p.wait()
    if r!=0 and rc==0: rc=r
sys.exit(rc)
'''


# Default multi-GPU policy for GPU ILE jobs when RIFT_ILE_GPU_FANOUT is unset.
# 'all' = grab EVERY physical GPU on the node and split the ILE batch across them
# (request_GPUs stays 1, so matching is unchanged -- the job lands on any GPU node,
# then uses all of that node's GPUs).  This assumes whole nodes are reserved; on a
# SHARED multi-GPU node it would step on co-scheduled jobs, so set RIFT_ILE_GPU_FANOUT=1
# (or 'single'/'off', or --ile-gpu-fanout 1) to fall back to the old single-GPU run.
# We deliberately do NOT use 'auto-max-N' (partitionable-GPU-slot) as the default:
# partitionable GPU slots are not considered a sustainable long-term path.
DEFAULT_ILE_GPU_FANOUT = 'all'


def _raw_ile_gpu_fanout():
    """RIFT_ILE_GPU_FANOUT with the default applied and aliases normalised.
    'single'/'off' -> '1'.  Returns a lowercase string."""
    raw = os.environ.get('RIFT_ILE_GPU_FANOUT')
    if raw is None or raw.strip() == '':
        raw = DEFAULT_ILE_GPU_FANOUT
    low = raw.strip().lower()
    if low in ('single', 'off'):
        return '1'
    return low


def ile_gpu_fanout_value():
    """Launcher directive baked into ile_pre.sh, resolved from RIFT_ILE_GPU_FANOUT
    at DAG-build time.  Recognised values (see ile_gpu_request for the matching
    condor request):
       '1' / 'single' / 'off'  -> no fan-out, single-GPU run (the fallback)
       'all'  (DEFAULT)        -> split across EVERY physical GPU (ignore CVD; whole node)
       N (int)                 -> split the granted GPUs into <=N shards
       'auto'                  -> split across exactly the GPUs condor granted (CUDA_VISIBLE_DEVICES)
       'auto-max-N'            -> adaptive (partitionable slots): condor grants 1..N GPUs;
                                  launcher splits across the granted set, so baked value is 'auto'."""
    low = _raw_ile_gpu_fanout()
    if low.startswith('auto-max-'):
        return 'auto'
    return low


def ile_gpu_request():
    """Resolve RIFT_ILE_GPU_FANOUT into the condor (request_gpus, request_cpus)
    values for an ILE job.  Each is an int (fixed count) OR a string ClassAd
    expression (adaptive).  Returns (1, 1) for the default 'all' and for 'auto'/'off'
    (those keep request_GPUs=1 -- 'all'/'auto' obtain their GPUs at runtime from a node
    you have reserved; the request cannot size them ahead of time).

    'auto-max-N' emits an expression that requests up to N of the capability-matching
    GPUs actually available on the matched (partitionable) slot.  Override the expression
    with RIFT_ILE_GPU_REQUEST_EXPR if your pool exposes GPU counts differently
    (verify the attribute with `condor_status -long <gpu-node>`).  Partitionable GPU
    slots are not the recommended path; 'all' is the default instead."""
    low = _raw_ile_gpu_fanout()
    if low in ('', '0', '1', 'auto', 'all'):
        return (1, 1)
    if low.startswith('auto-max-'):
        try:
            cap = max(1, int(low.rsplit('-', 1)[1]))
        except ValueError:
            return (1, 1)
        expr = os.environ.get('RIFT_ILE_GPU_REQUEST_EXPR')
        if not expr:
            cm = "countMatches(RequireGPUs, AvailableGPUs)"
            expr = "ifThenElse({cm} >= {N}, {N}, ifThenElse({cm} >= 1, {cm}, 1))".format(cm=cm, N=cap)
        return (expr, expr)
    try:
        n = max(1, int(low))
        return (n, n)
    except ValueError:
        return (1, 1)


ILE_EXE_ARG = '--rift-ile-exe='


def ile_invocation_shell(exe, fanout=None, exe_from_arg=False):
    """Shell snippet invoking the ILE executable `exe` with multi-GPU fan-out
    (RIFT_ILE_GPU_FANOUT).  The launcher reads its source from stdin via a quoted
    here-doc, so the ILE arguments in "$@" (including nested-quoted values) pass
    through untouched; with fan-out disabled it just exec()s the binary.

    The build-time fan-out value is BAKED into ile_pre.sh as the runtime default
    (still overridable at runtime), so the job does not depend on the submit/
    execute environment propagating RIFT_ILE_GPU_FANOUT -- needed for asimov,
    which can only set the value at DAG-build time.

    With exe_from_arg, a ``--rift-ile-exe=<path>`` argument (added per matched
    machine by a container family with ILE profiles) is removed from the ILE
    arguments and replaces `exe`; without that argument `exe` runs."""
    if fanout is None:
        fanout = ile_gpu_fanout_value()
    select = ''
    exe_word = exe
    if exe_from_arg:
        select = (
            'RIFT_ILE_EXE_SEL=""; RIFT_ILE_ARGS=()\n'
            + 'for a in "$@"; do case "$a" in ' + ILE_EXE_ARG + '*) RIFT_ILE_EXE_SEL="${a#' + ILE_EXE_ARG
            + '}";; *) RIFT_ILE_ARGS+=("$a");; esac; done\n'
            + 'set -- ${RIFT_ILE_ARGS[@]+"${RIFT_ILE_ARGS[@]}"}\n'
        )
        exe_word = '${RIFT_ILE_EXE_SEL:-' + exe + '}'
    return (
        select
        + 'PY=python3; command -v python3 >/dev/null 2>&1 || PY=python\n'
        + 'export RIFT_ILE_GPU_FANOUT="${RIFT_ILE_GPU_FANOUT:-' + str(fanout) + '}"\n'
        + 'exec "$PY" - "' + exe_word + '" "$@" <<\'RIFT_ILE_MULTIGPU_EOF\'\n'
        + ILE_MULTIGPU_LAUNCHER_PY
        + '\nRIFT_ILE_MULTIGPU_EOF\n'
    )


def mkdir(dir_name):
    try:
        os.mkdir(dir_name)
    except OSError:
        pass


def generate_job_id():
    """Generate a unique md5 hash for use as a job ID."""
    t = str(int(time() * 1000))
    r = str(int(np.random.random() * 100000000000000000))
    return md5((t + r).encode("utf-8")).hexdigest()



def bilby_ish_string_to_dict(my_str):
    items = my_str.replace('{', '').replace('}', '').strip().split(',')
    items = [x for x in items if len(x) > 0]
    pseudo_dict = {}
    for item in items:
        key, val = item.split(':')
        pseudo_dict[key] = val
    return pseudo_dict


def match_expr(my_list, my_expr):
    list_out = []
    p = re.compile(my_expr.replace('*', '.*'))
    for name in my_list:
        if p.match(name):
            list_out.append(name)
    print("  RESOLVE: for {} found ".format(my_expr), list_out)
    return list_out


def build_resolved_env(my_str):
    env_dict = os.environ
    str_out = ""
    for pat in my_str.split(','):
        print("  RESOLVE: building env for ", pat)
        if ('*' in pat):
            list_out = match_expr(list(env_dict.keys()), pat)
        else:
            list_out = [pat] if pat in env_dict else []
        for name in list_out:
            str_out += (" {}={} ".format(name, env_dict[name]))
    return str_out


default_resolved_env = None
default_resolved_osg_env = None
if 'RIFT_GETENV_RESOLVE' in os.environ:
    default_resolved_env = build_resolved_env(default_getenv_value)
    default_resolved_osg_env = build_resolved_env(default_getenv_osg_value)


# ===========================================================================
# Backend-neutral workflow data model
# ===========================================================================
#
# These classes are plain data containers.  They expose the historical
# ``glue.pipeline.CondorDAGJob`` API as a facade so that existing RIFT code
# continues to work, but the underlying state is fully generic and contains
# no Condor-specific encoding.  At ``write_sub_file()`` / ``write_concrete_dag()``
# time, the active :class:`WorkflowBackend` is asked to translate this state
# into the appropriate per-system artefact (Condor submit file, sbatch script,
# ...).
# ===========================================================================


# Set of HTCondor "request_*" / submit-file commands that map to semantic
# resource concepts shared by most batch systems.  When ``add_condor_cmd`` is
# called with one of these, we *also* record it as a structured resource so
# non-Condor backends can use it.
_RESOURCE_KEYS = {
    "request_memory": "memory",
    "request_disk": "disk",
    "request_cpus": "cpus",
    "request_gpus": "gpus",
    "request_GPUs": "gpus",
    "+MaxRunTimeMinutes": "runtime_minutes",
    "MY.MaxRunTimeMinutes": "runtime_minutes",
    "max_runtime_minutes": "runtime_minutes",
}


class _GenericJob(object):
    """Backend-neutral description of a single job/task.

    Exposes the legacy ``glue.pipeline.CondorDAGJob`` API as a facade.  All
    ``add_*`` / ``set_*`` calls just record state; the actual on-disk artefact
    is produced by the active :class:`WorkflowBackend` when
    :meth:`write_sub_file` is called.
    """

    def __init__(self, universe="vanilla", executable=None):
        # Generic, backend-neutral state
        self.universe = universe         # "vanilla", "local", ... -- backends interpret per-system
        self.executable = executable
        self.opts = []                   # list of (name, value-or-None) for --opts
        self.short_opts = []             # list of (name, value)        for -opts
        self.file_opts = []              # list of (name, value)        for file--opts
        self.var_opts = []               # variable opts (filled per-node from macros)
        self.arguments = []              # positional arguments
        self.literal_argv = []           # argv tokens encoded only by the emitting backend
        self.environment = {}            # explicit env: dict of name -> value
        self.inherit_environment = False # condor's "getenv = True" / slurm's "--export=ALL"
        self.condor_cmds = []            # raw Condor submit-file commands (escape hatch / passthrough)
        self.resources = {}              # structured: memory, disk, cpus, gpus, runtime_minutes
        # Files
        self.sub_file = None
        self.log_file = None
        self.stdout_file = None
        self.stderr_file = None
        # Replicas (Condor "queue N", Slurm "--array")
        self.queue_count = 1

    # ------------------------------------------------------------------
    # Compatibility shims: legacy "private" attribute access
    # ------------------------------------------------------------------
    @property
    def _CondorJob__queue(self):
        return self.queue_count

    @_CondorJob__queue.setter
    def _CondorJob__queue(self, value):
        self.queue_count = int(value)

    @property
    def _CondorJob__arguments(self):
        return self.arguments

    @_CondorJob__arguments.setter
    def _CondorJob__arguments(self, value):
        self.arguments = list(value)

    # ------------------------------------------------------------------
    # Facade API (legacy CondorDAGJob method names)
    # ------------------------------------------------------------------
    def set_universe(self, universe):
        self.universe = universe

    def set_executable(self, executable):
        self.executable = executable

    def set_sub_file(self, fname):
        self.sub_file = fname

    def get_sub_file(self):
        return self.sub_file

    def set_log_file(self, fname):
        self.log_file = fname

    def set_stdout_file(self, fname):
        self.stdout_file = fname

    def set_stderr_file(self, fname):
        self.stderr_file = fname

    def add_opt(self, name, value=None):
        self.opts.append((name, value))

    def add_short_opt(self, name, value):
        self.short_opts.append((name, value))

    def add_var_opt(self, name):
        self.var_opts.append(name)

    def add_file_opt(self, name, value):
        self.file_opts.append((name, value))

    def add_arg(self, arg):
        self.arguments.append(arg)

    def add_condor_cmd(self, key, value):
        """Record a HTCondor submit-file command.

        For commands that map to a *semantic* resource concept
        (``request_memory``, ``request_disk``, ``request_cpus``,
        ``request_gpus``, runtime limits) we also store the value as a
        structured :attr:`resources` entry so non-Condor backends can use it.
        Commands that have no portable equivalent (``MY.flock_local``,
        ``+SingularityImage``, ...) are stored verbatim and only Condor-style
        backends will emit them; other backends may emit them as comments.
        """
        # Capture a few well-known semantic commands
        if key == "getenv":
            self.inherit_environment = (str(value).strip().lower() in ("true", "1", "yes"))
        elif key == "environment":
            # Condor environment string: a flat "K=V K=V" sequence (possibly quoted).
            self._merge_environment_string(value)
        else:
            mapped = _RESOURCE_KEYS.get(key)
            if mapped is not None:
                self.resources[mapped] = value
        self.condor_cmds.append((key, value))

    def _merge_environment_string(self, value):
        """Best-effort parse of a Condor 'environment = ...' string."""
        s = str(value).strip()
        # Strip surrounding quotes if present
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            s = s[1:-1]
        try:
            tokens = shlex.split(s)
        except ValueError:
            tokens = s.split()
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                self.environment[k] = v

    # ------------------------------------------------------------------
    # Emission
    # ------------------------------------------------------------------
    def write_sub_file(self):
        """Hand the job to the active backend, which writes the submit artefact."""
        if self.sub_file is None:
            raise RuntimeError("write_sub_file: no sub-file path set")
        get_backend().emit_job(self, self.sub_file)

    # Useful for tests / debugging
    def to_dict(self):
        return {
            "universe": self.universe,
            "executable": self.executable,
            "opts": list(self.opts),
            "short_opts": list(self.short_opts),
            "file_opts": list(self.file_opts),
            "var_opts": list(self.var_opts),
            "arguments": list(self.arguments),
            "environment": dict(self.environment),
            "inherit_environment": self.inherit_environment,
            "condor_cmds": list(self.condor_cmds),
            "resources": dict(self.resources),
            "sub_file": self.sub_file,
            "log_file": self.log_file,
            "stdout_file": self.stdout_file,
            "stderr_file": self.stderr_file,
            "queue_count": self.queue_count,
        }


def _make_unique_node_name(prefix):
    """Return a globally-unique node name of the form ``<prefix>-<md5>``.

    Mirrors ``glue.pipeline.CondorDAGNode``: the md5 hash is generated from
    ``time() * 1000`` plus a random integer, so two workflows constructed in
    different processes (or the same process) cannot collide accidentally
    when their ``.dag`` files are merged.  ``generate_job_id()`` is exposed
    as the helper that produces the hash.
    """
    safe_prefix = re.sub(r"\W+", "_", prefix or "job") or "job"
    return "{}-{}".format(safe_prefix, generate_job_id())


class _GenericNode(object):
    """A node in a workflow DAG.  Bound to a :class:`_GenericJob`.

    Each node carries a globally-unique ``name`` (and equivalent
    ``_CondorDAGNode__md5name``) so multiple workflows can be combined
    without identifier collisions.  The legacy ``_CondorDAGNode__md5name``
    private attribute is preserved so external code that reaches for that
    name (e.g. when wiring up ``SCRIPT POST`` items by hand) keeps working.
    """

    def __init__(self, job):
        self.job = job
        self.macros = {}
        self.category = None
        self.retry = 0
        self.parents = []
        prefix = os.path.basename(getattr(job, "executable", None) or "") or "job"
        self.name = _make_unique_node_name(prefix)
        # glue.pipeline.CondorDAGNode stores its globally-unique id under
        # ``self.__md5name`` (which Python name-mangles to
        # ``_CondorDAGNode__md5name``).  Mirror that exact attribute name so
        # consumer code that hard-codes it keeps working.
        self._CondorDAGNode__md5name = self.name

    # Compatibility names from glue.pipeline
    def get_name(self):
        return self.name

    def set_name(self, name):
        """Override the node name (e.g. for legibility).  Keeps the legacy
        ``_CondorDAGNode__md5name`` attribute in sync."""
        self.name = name
        self._CondorDAGNode__md5name = name

    def add_macro(self, key, value):
        self.macros[str(key)] = value

    def set_category(self, category):
        self.category = category

    def set_retry(self, n):
        self.retry = int(n)

    def add_parent(self, parent_node):
        self.parents.append(parent_node)


class _GenericSubdagNode(_GenericNode):
    """A node that represents an external sub-DAG (Condor: ``SUBDAG EXTERNAL``)."""

    def __init__(self, subdag_file):
        # Don't go through _GenericNode.__init__ -- there's no underlying job.
        self.job = None
        self.macros = {}
        self.category = None
        self.retry = 0
        self.parents = []
        self.subdag_file = subdag_file
        self.name = _make_unique_node_name("subdag")
        self._CondorDAGNode__md5name = self.name


class _GenericManJob(object):
    """Wrapper for an external sub-DAG, the moral equivalent of
    ``glue.pipeline.CondorDAGManJob``."""

    def __init__(self, dag_file):
        self.dag_file = dag_file

    def create_node(self):
        return _GenericSubdagNode(self.dag_file)


class _GenericDAG(object):
    """Backend-neutral workflow / DAG container.

    In addition to the basic node graph, the DAG carries the *control-logic*
    overlays that HTCondor's DAGMan supports natively:

      * **per-node pre/post scripts** -- analogous to ``SCRIPT PRE`` /
        ``SCRIPT POST`` directives.  These run on the submit node before /
        after the corresponding job.
      * **abort-on hooks** -- analogous to ``ABORT-DAG-ON``: if the named
        node returns the given exit code, the DAG aborts (optionally with
        a specific success/failure return value).
      * **dot visualisation file** -- ``DOT`` directive.
      * **escape-hatch raw directives** -- arbitrary backend-native lines
        appended verbatim by the active backend.

    Each backend is responsible for translating these into its native form:
    HTCondor / glue.pipeline emit DAGMan directives unchanged; the Slurm
    backend translates pre/post into pre-sbatch shell stanzas and
    afterany-dependency wrapper jobs respectively, and emits the rest as
    documented comments where there's no direct equivalent.

    The control-logic accessors can be called either *before*
    :meth:`write_concrete_dag` (in which case they're emitted alongside
    the rest of the DAG) or *after* (in which case the active backend is
    asked to append them to the artefact it already produced -- this
    matches the legacy pattern of ``open(dag_file, "a").write(...)`` that
    older RIFT bin/ scripts use).
    """

    def __init__(self, log=None):
        self.log = log
        self.dag_file = None
        self.nodes = []
        # Control-logic overlays
        self.script_pre = []        # list of (node_or_name, exe, args_str)
        self.script_post = []       # list of (node_or_name, exe, args_str)
        self.abort_on = []          # list of (node_or_name, exit_code, return_value)
        self.dot_file = None
        self.extra_directives = []  # list of raw lines (escape hatch)
        self._already_written = False

    def set_dag_file(self, name):
        self.dag_file = name

    def add_node(self, node):
        self.nodes.append(node)

    @staticmethod
    def _node_name(node_or_name):
        """Accept either a node instance or its bare name string."""
        if isinstance(node_or_name, str):
            return node_or_name
        # Prefer the legacy ``_CondorDAGNode__md5name`` attribute so we
        # match exactly what HTCondor / glue.pipeline already use.
        return (
            getattr(node_or_name, "_CondorDAGNode__md5name", None)
            or getattr(node_or_name, "name", None)
            or str(node_or_name)
        )

    def add_script_pre(self, node, executable, *args):
        """Add a SCRIPT PRE hook for *node* (executable + args)."""
        entry = (self._node_name(node), str(executable),
                 " ".join(str(a) for a in args))
        self.script_pre.append(entry)
        if self._already_written:
            get_backend().append_script_pre(self, *entry)

    def add_script_post(self, node, executable, *args):
        """Add a SCRIPT POST hook for *node* (executable + args)."""
        entry = (self._node_name(node), str(executable),
                 " ".join(str(a) for a in args))
        self.script_post.append(entry)
        if self._already_written:
            get_backend().append_script_post(self, *entry)

    def add_abort_on(self, node, exit_code, return_value=0):
        """Add an ABORT-DAG-ON hook: if *node* returns *exit_code*, abort
        the DAG with overall exit *return_value*."""
        entry = (self._node_name(node), int(exit_code), int(return_value))
        self.abort_on.append(entry)
        if self._already_written:
            get_backend().append_abort_on(self, *entry)

    def set_dot_file(self, path):
        """Request a DAG visualisation file (DOT directive)."""
        self.dot_file = path
        if self._already_written:
            get_backend().append_dot_file(self, path)

    def add_extra_directive(self, line):
        """Append a raw backend-native directive line.  Escape hatch for
        anything the structured API doesn't cover."""
        self.extra_directives.append(line)
        if self._already_written:
            get_backend().append_extra_directive(self, line)

    def write_concrete_dag(self):
        """Hand the DAG to the active backend, which writes the workflow artefact."""
        if self.dag_file is None:
            raise RuntimeError("write_concrete_dag: no dag file set")
        get_backend().emit_dag(self, self.dag_file)
        self._already_written = True

    @property
    def output_path(self):
        """Path the active backend actually wrote to.

        Useful when external code wants to append further directives.  For
        HTCondor / glue this is ``<dag_file>.dag``; for Slurm it's the
        ``_dag.sh`` driver script.
        """
        if self.dag_file is None:
            return None
        return get_backend().output_path_for_dag(self.dag_file)


# ===========================================================================
# Backend abstraction
# ===========================================================================


class WorkflowBackend(abc.ABC):
    """Abstract base class for execution-system backends.

    A backend takes the backend-neutral :class:`_GenericJob` /
    :class:`_GenericDAG` containers and produces whatever artefacts the
    target execution system expects (submit files, sbatch scripts, shell
    drivers, ...).
    """

    #: Short identifier used to register the backend.
    name = None

    @classmethod
    def is_available(cls):
        """Return ``True`` if the backend's runtime dependencies are installed.

        Used during auto-detection.  Backends that have no python-importable
        dependency (e.g. Slurm, which is detected by the presence of
        ``sbatch`` on the host running the workflow) should return ``False``
        from auto-detect-time and be selected explicitly.
        """
        return True

    @abc.abstractmethod
    def emit_job(self, job, path):
        """Write the submit artefact for *job* to *path*."""

    @abc.abstractmethod
    def emit_dag(self, dag, path):
        """Write the workflow driver artefact for *dag* to *path*."""

    # ------------------------------------------------------------------
    # DAG-level control-logic overlays.
    #
    # The default behaviour of every ``append_*`` method is to write a
    # single backend-native line into ``output_path_for_dag(dag.dag_file)``.
    # Subclasses override the formatters via ``format_*``; only Slurm
    # needs to fully override ``append_script_post`` etc. because its
    # control-logic equivalent isn't a single text line.
    # ------------------------------------------------------------------

    def output_path_for_dag(self, dag_file):
        """Return the absolute path the backend wrote (or will write)
        for *dag_file*.  Default: append ``.dag`` if missing."""
        if dag_file.endswith(".dag"):
            return dag_file
        return dag_file + ".dag"

    def format_script_pre(self, name, exe, args_str):
        return "SCRIPT PRE {} {} {}\n".format(name, exe, args_str).rstrip(" \n") + "\n"

    def format_script_post(self, name, exe, args_str):
        return "SCRIPT POST {} {} {}\n".format(name, exe, args_str).rstrip(" \n") + "\n"

    def format_abort_on(self, name, exit_code, return_value):
        return "ABORT-DAG-ON {} {} RETURN {}\n".format(name, exit_code, return_value)

    def format_dot_file(self, path):
        return "DOT {}\n".format(path)

    def _append_to_output(self, dag, text):
        path = self.output_path_for_dag(dag.dag_file)
        with open(path, "a") as fh:
            fh.write(text)

    def append_script_pre(self, dag, name, exe, args_str):
        self._append_to_output(dag, self.format_script_pre(name, exe, args_str))

    def append_script_post(self, dag, name, exe, args_str):
        self._append_to_output(dag, self.format_script_post(name, exe, args_str))

    def append_abort_on(self, dag, name, exit_code, return_value):
        self._append_to_output(dag, self.format_abort_on(name, exit_code, return_value))

    def append_dot_file(self, dag, path):
        self._append_to_output(dag, self.format_dot_file(path))

    def append_extra_directive(self, dag, line):
        if not line.endswith("\n"):
            line = line + "\n"
        self._append_to_output(dag, line)

    def _emit_dag_control_overlays(self, dag, fh):
        """Helper for emit_dag implementations that produce a single
        text artefact: write all the captured control-logic overlays
        appended to the workflow body."""
        for name, exe, args_str in dag.script_pre:
            fh.write(self.format_script_pre(name, exe, args_str))
        for name, exe, args_str in dag.script_post:
            fh.write(self.format_script_post(name, exe, args_str))
        for name, exit_code, return_value in dag.abort_on:
            fh.write(self.format_abort_on(name, exit_code, return_value))
        if dag.dot_file is not None:
            fh.write(self.format_dot_file(dag.dot_file))
        for line in dag.extra_directives:
            if not line.endswith("\n"):
                line = line + "\n"
            fh.write(line)

    # Defaults useful for sub-classes
    @staticmethod
    def _build_argument_string(job, var_ref, shell=False):
        """Render a job's argument list as a single command-line string.

        *var_ref* is a callable mapping a variable-opt name to whatever string
        should be substituted at submit time (e.g. ``"$(macroevent)"`` for
        Condor, ``"${event}"`` for Slurm).
        """
        parts = []
        if job.literal_argv:
            parts.append(shlex.join(job.literal_argv) if shell else quote_arguments(job.literal_argv))
        for name, value in job.opts:
            if value is None or value == "":
                parts.append("--{}".format(name))
            else:
                parts.append("--{}={}".format(name, value))
        for name, value in job.short_opts:
            parts.append("-{} {}".format(name, value))
        for name, value in job.file_opts:
            parts.append("--{}={}".format(name, value))
        for name in job.var_opts:
            parts.append("--{}={}".format(name, var_ref(name)))
        for arg in job.arguments:
            parts.append(str(arg))
        return " ".join(parts)


# ---------------------------------------------------------------------------
# HTCondor backend (modern python bindings)
# ---------------------------------------------------------------------------

class HTCondorBackend(WorkflowBackend):
    """HTCondor backend using the modern ``htcondor`` python bindings.

    Submit descriptions are constructed via :class:`htcondor.Submit` (which
    validates the result) and rendered to text.  DAG files are emitted as
    plain text in HTCondor DAGMan format.
    """

    name = "htcondor"

    @classmethod
    def is_available(cls):
        try:
            import htcondor  # noqa: F401
            return True
        except Exception:
            return False

    def __init__(self):
        try:
            import htcondor
            self._htcondor = htcondor
        except Exception:
            self._htcondor = None

    @staticmethod
    def _var_ref(name):
        return "$(macro{})".format(name.replace("-", "_"))

    def _build_submit_dict(self, job):
        sub = {}
        if job.universe is not None:
            sub["universe"] = job.universe
        if job.executable is not None:
            sub["executable"] = str(job.executable)
        args = self._build_argument_string(job, self._var_ref)
        if args:
            # Condor "new arguments syntax": the entire argument string must
            # be wrapped in double quotes.  glue.pipeline.CondorDAGJob's
            # write_sub_file() does this, so the legacy implementation
            # emitted `arguments = "..."`.  Without the outer quotes Condor
            # falls back to the old arguments syntax, which parses brackets,
            # commas, and embedded single-quoted tokens differently -- e.g.
            # `'[0.2,0.2499]'` reaches the executable as a different argv
            # string.  Re-wrap here so we exactly match the glue behaviour.
            if not (args.startswith('"') and args.endswith('"')):
                args = '"' + args + '"'
            sub["arguments"] = args
        if job.log_file:
            sub["log"] = job.log_file
        if job.stdout_file:
            sub["output"] = job.stdout_file
        if job.stderr_file:
            sub["error"] = job.stderr_file
        # condor_cmds includes both well-known and custom commands; pass them all through.
        for key, value in job.condor_cmds:
            sub[key] = "" if value is None else str(value)
        return sub

    def emit_job(self, job, path):
        sub_dict = self._build_submit_dict(job)
        text = None
        if self._htcondor is not None:
            try:
                submit = self._htcondor.Submit(sub_dict)
                text = str(submit)
                if not text.endswith("\n"):
                    text += "\n"
                text += "queue {}\n".format(job.queue_count)
            except Exception:
                text = None
        if text is None:
            text = self._render_submit_text(sub_dict, job.queue_count)
        with open(path, "w") as fh:
            fh.write(text)

    def _render_submit_text(self, sub_dict, queue_count):
        ordered = ["universe", "executable", "arguments", "log", "output", "error"]
        lines, seen = [], set()
        for k in ordered:
            if k in sub_dict:
                lines.append("{} = {}".format(k, sub_dict[k]))
                seen.add(k)
        for k, v in sub_dict.items():
            if k in seen:
                continue
            lines.append("{} = {}".format(k, v))
        lines.append("queue {}".format(queue_count))
        return "\n".join(lines) + "\n"

    def emit_dag(self, dag, path):
        if not path.endswith(".dag"):
            path = path + ".dag"
        with open(path, "w") as fh:
            for node in dag.nodes:
                if isinstance(node, _GenericSubdagNode):
                    fh.write("SUBDAG EXTERNAL {} {}\n".format(node.name, node.subdag_file))
                else:
                    sub = node.job.get_sub_file()
                    if sub is None:
                        raise RuntimeError(
                            "node {} references a job with no sub-file".format(node.name)
                        )
                    fh.write("JOB {} {}\n".format(node.name, sub))
                if node.macros:
                    items = " ".join('{}="{}"'.format(k, v) for k, v in node.macros.items())
                    fh.write("VARS {} {}\n".format(node.name, items))
                if node.category:
                    fh.write("CATEGORY {} {}\n".format(node.name, node.category))
                if node.retry:
                    fh.write("RETRY {} {}\n".format(node.name, node.retry))
            for node in dag.nodes:
                for parent in node.parents:
                    fh.write("PARENT {} CHILD {}\n".format(parent.name, node.name))
            # Control-logic overlays (SCRIPT POST, ABORT-DAG-ON, DOT, ...)
            self._emit_dag_control_overlays(dag, fh)


# ---------------------------------------------------------------------------
# glue.pipeline fallback backend
# ---------------------------------------------------------------------------

class GluePipelineBackend(WorkflowBackend):
    """Legacy fallback that drives ``glue.pipeline`` to produce submit / DAG
    files.

    The generic :class:`_GenericJob` / :class:`_GenericDAG` state is replayed
    onto a freshly-constructed ``glue.pipeline.CondorDAGJob`` /
    ``glue.pipeline.CondorDAG`` at emit time.  This means consumers see the
    same backend-neutral surface as under HTCondor, but the actual file I/O
    is handled by ``glue``.
    """

    name = "glue"

    @classmethod
    def is_available(cls):
        try:
            from glue import pipeline  # noqa: F401
            return True
        except Exception:
            return False

    def __init__(self):
        from glue import pipeline as _p
        self._pipeline = _p
        # Translation cache so a node in emit_dag can find the glue object
        # that was created to back its underlying _GenericJob, and so an
        # already-submitted glue node isn't rebuilt.
        self._glue_jobs_by_id = {}
        self._glue_nodes_by_id = {}

    def _make_glue_job(self, job):
        gid = id(job)
        if gid in self._glue_jobs_by_id:
            return self._glue_jobs_by_id[gid]
        gjob = self._pipeline.CondorDAGJob(universe=job.universe, executable=job.executable)
        if job.sub_file is not None:
            gjob.set_sub_file(job.sub_file)
        # glue.pipeline insists that log/stdout/stderr files all be set,
        # raising CondorSubmitError otherwise; htcondor and slurm tolerate
        # their absence.  Smooth over the difference by deriving defaults
        # from the sub-file whenever the caller didn't supply one.
        if job.sub_file is not None:
            base, _ = os.path.splitext(job.sub_file)
        else:
            base = None
        log_file = job.log_file
        if log_file is None and base is not None:
            log_file = base + ".log"
        if log_file is not None:
            gjob.set_log_file(log_file)
        stdout_file = job.stdout_file
        if stdout_file is None and base is not None:
            stdout_file = base + ".out"
        if stdout_file is not None:
            gjob.set_stdout_file(stdout_file)
        stderr_file = job.stderr_file
        if stderr_file is None and base is not None:
            stderr_file = base + ".err"
        if stderr_file is not None:
            gjob.set_stderr_file(stderr_file)
        if job.literal_argv:
            encoded = quote_arguments(job.literal_argv)
            # Keep literal ILE options before the per-node event macro, as in
            # the historical glue writer. Other literal positional argv goes
            # through add_arg; ILE's prefix always begins with a long option.
            if encoded.startswith('--'):
                gjob.add_opt(encoded[2:], '')
            else:
                gjob.add_arg(encoded)
        for n, v in job.opts:
            gjob.add_opt(n, v)
        for n, v in job.short_opts:
            gjob.add_short_opt(n, v)
        for n, v in job.file_opts:
            gjob.add_file_opt(n, v)
        for n in job.var_opts:
            gjob.add_var_opt(n)
        for arg in job.arguments:
            gjob.add_arg(arg)
        for k, v in job.condor_cmds:
            gjob.add_condor_cmd(k, v)
        try:
            # glue.pipeline stores the queue count in this private attribute.
            gjob._CondorJob__queue = job.queue_count
        except Exception:
            pass
        self._glue_jobs_by_id[gid] = gjob
        return gjob

    def emit_job(self, job, path):
        gjob = self._make_glue_job(job)
        # Make sure sub-file path matches what the caller asked for
        gjob.set_sub_file(path)
        gjob.write_sub_file()

    def emit_dag(self, dag, path):
        gdag = self._pipeline.CondorDAG(log=(dag.log or os.getcwd()))
        # Build glue nodes
        glue_nodes = {}
        for node in dag.nodes:
            if isinstance(node, _GenericSubdagNode):
                # glue's CondorDAGManJob/create_node()
                man = self._pipeline.CondorDAGManJob(node.subdag_file)
                gnode = man.create_node()
            else:
                gjob = self._make_glue_job(node.job)
                gnode = self._pipeline.CondorDAGNode(gjob)
            for k, v in node.macros.items():
                gnode.add_macro(k, v)
            if node.category:
                gnode.set_category(node.category)
            if node.retry:
                gnode.set_retry(node.retry)
            glue_nodes[id(node)] = gnode
        # Wire up parents
        for node in dag.nodes:
            gnode = glue_nodes[id(node)]
            for parent in node.parents:
                if id(parent) in glue_nodes:
                    gnode.add_parent(glue_nodes[id(parent)])
        for node in dag.nodes:
            gdag.add_node(glue_nodes[id(node)])
        # glue.pipeline.CondorDAG.write_concrete_dag() always appends a
        # ".dag" suffix.  If the caller already passed a path ending in
        # ".dag" we'd get "wf.dag.dag" otherwise; strip the suffix so the
        # final file lands at the path we were asked for.
        if path.endswith(".dag"):
            glue_path = path[:-4]
        else:
            glue_path = path
        gdag.set_dag_file(glue_path)
        gdag.write_concrete_dag()
        # Append the control-logic overlays directly to the file glue
        # produced (glue.pipeline does not expose its own SCRIPT POST /
        # ABORT-DAG-ON / DOT API).
        final_path = self.output_path_for_dag(path)
        with open(final_path, "a") as fh:
            self._emit_dag_control_overlays(dag, fh)

    def output_path_for_dag(self, dag_file):
        # glue.pipeline always lands the dag at ``<basename>.dag``.
        return dag_file if dag_file.endswith(".dag") else dag_file + ".dag"


# ---------------------------------------------------------------------------
# Slurm backend
# ---------------------------------------------------------------------------

class SlurmBackend(WorkflowBackend):
    """Slurm backend.

    Each :class:`_GenericJob` is emitted as an ``sbatch`` script.  Resource
    requests, queue counts, environments, etc. are translated into
    ``#SBATCH`` directives where a portable mapping exists.  A workflow
    :class:`_GenericDAG` is emitted as a shell driver script that submits
    its jobs in topological order with ``sbatch --dependency=afterok:...``
    chains.

    Things that don't have a portable Slurm equivalent (e.g.
    ``MY.flock_local``, ``+SingularityImage``, condor universe ``local``)
    are emitted as ``# HTCondor: ...`` comments in the sbatch script so the
    information is preserved but inert under Slurm.
    """

    name = "slurm"

    @classmethod
    def is_available(cls):
        # We can run on a login node without sbatch installed (we'll just
        # write the scripts), so don't gate on `sbatch`.  However, we don't
        # want auto-detection to pick Slurm by default since that would
        # silently override Condor on misconfigured machines.
        return False

    def emit_job(self, job, path):
        lines = ["#!/bin/bash", ""]

        # Map structured resources / common semantics to #SBATCH directives.
        directives = []
        if job.resources.get("memory"):
            directives.append("--mem={}".format(self._coerce_mem(job.resources["memory"])))
        if job.resources.get("cpus"):
            directives.append("--cpus-per-task={}".format(job.resources["cpus"]))
        if job.resources.get("gpus"):
            directives.append("--gres=gpu:{}".format(job.resources["gpus"]))
        if job.resources.get("runtime_minutes"):
            directives.append("--time={}".format(self._coerce_time(job.resources["runtime_minutes"])))
        if job.resources.get("disk"):
            directives.append("--tmp={}".format(self._coerce_mem(job.resources["disk"])))
        if job.queue_count and int(job.queue_count) > 1:
            directives.append("--array=0-{}".format(int(job.queue_count) - 1))
        if job.stdout_file:
            directives.append("--output={}".format(job.stdout_file))
        if job.stderr_file:
            directives.append("--error={}".format(job.stderr_file))
        # Job name from the executable, useful in squeue
        if job.executable:
            directives.append("--job-name={}".format(os.path.basename(str(job.executable))))
        # Map condor's "accounting_group" / "accounting_group_user" if present
        for key, value in job.condor_cmds:
            if key == "accounting_group":
                directives.append("--account={}".format(value))
            elif key == "+SlurmPartition" or key == "MY.SlurmPartition":
                directives.append("--partition={}".format(self._unquote(value)))
            elif key == "+SlurmQOS" or key == "MY.SlurmQOS":
                directives.append("--qos={}".format(self._unquote(value)))

        for d in directives:
            lines.append("#SBATCH {}".format(d))

        # Environment
        if job.inherit_environment:
            lines.append("#SBATCH --export=ALL")
        elif job.environment:
            kvs = ",".join("{}={}".format(k, v) for k, v in job.environment.items())
            lines.append("#SBATCH --export={}".format(kvs))

        # Preserve all condor commands as comments so the information isn't lost
        if job.condor_cmds:
            lines.append("")
            lines.append("# Original HTCondor submit-file commands (preserved for reference):")
            for k, v in job.condor_cmds:
                lines.append("#   {} = {}".format(k, v))

        # When queue_count > 1, the per-task variable opt substitution should
        # use SLURM_ARRAY_TASK_ID; when there's only one task we still pass
        # macros via per-job environment variables (the dag driver script
        # will set them via --export when submitting).
        def slurm_var(name):
            ev = "SLURM_VAR_" + re.sub(r"\W+", "_", name).upper()
            return "${" + ev + "}"

        args = self._build_argument_string(job, slurm_var, shell=True)
        lines.append("")
        if not job.executable:
            raise RuntimeError("SlurmBackend.emit_job: job has no executable")
        if args:
            lines.append("exec {} {}".format(job.executable, args))
        else:
            lines.append("exec {}".format(job.executable))
        text = "\n".join(lines) + "\n"
        with open(path, "w") as fh:
            fh.write(text)
        try:
            os.chmod(path, 0o755)
        except OSError:
            pass

    def output_path_for_dag(self, dag_file):
        """For Slurm, the workflow lands in a shell driver, not a .dag.

        Mapping:
          ``foo.dag``  → ``foo_dag.sh``
          ``foo.sh``   → ``foo.sh``
          otherwise    → ``foo.sh``
        """
        if dag_file.endswith(".sh"):
            return dag_file
        if dag_file.endswith(".dag"):
            return dag_file[:-4] + "_dag.sh"
        return dag_file + ".sh"

    def emit_dag(self, dag, path):
        """Emit a shell driver that submits the DAG via sbatch dependency chains.

        High-level DAGMan control directives are translated as follows:

        * ``RETRY`` per node          → ``--requeue`` on the corresponding sbatch
        * ``VARS k="v"`` per node     → ``--export=ALL,SLURM_VAR_K=v``
        * ``SCRIPT PRE`` per node     → bash command run before sbatch
        * ``SCRIPT POST`` per node    → ``sbatch --dependency=afterany:<jobid> --wrap=...``
                                        scheduled to run regardless of success/failure
        * ``ABORT-DAG-ON`` per node   → bash check that inspects the named
                                        job's exit code, scancels future
                                        dependents, and exits with the
                                        requested return value
        * ``DOT`` directive           → comment (Slurm has no equivalent)
        * Extra raw directives        → comment (escape hatch); preserved verbatim
        """
        path = self.output_path_for_dag(path)

        # Topological sort so we can emit submissions in dependency order
        order = self._topological_sort(dag.nodes)
        var_for_node_id = {}
        var_for_node_name = {}
        for i, node in enumerate(order):
            var = "JOBID_{}".format(i)
            var_for_node_id[id(node)] = var
            var_for_node_name[node.name] = var
        # Index pre/post hooks per node-name for quick lookup.
        pre_by_name = {}
        post_by_name = {}
        for name, exe, args in dag.script_pre:
            pre_by_name.setdefault(name, []).append((exe, args))
        for name, exe, args in dag.script_post:
            post_by_name.setdefault(name, []).append((exe, args))

        lines = [
            "#!/bin/bash",
            "# Slurm driver script for workflow",
            "# Submits each job via sbatch and chains them with --dependency=afterok",
            "set -euo pipefail",
            "",
        ]
        # Track post-script jobs we submitted so subsequent abort-on checks
        # can wait for them too.
        for node in order:
            var = var_for_node_id[id(node)]
            # SCRIPT PRE -- run synchronously before sbatch.
            for exe, args in pre_by_name.get(node.name, []):
                lines.append("# SCRIPT PRE for {}: {} {}".format(node.name, exe, args))
                lines.append("{} {}".format(exe, args).rstrip())

            if isinstance(node, _GenericSubdagNode):
                lines.append("# Sub-DAG: {}".format(node.subdag_file))
                lines.append('echo "Slurm backend: SUBDAG nodes are not supported natively; '
                             'driving sub-script {} via bash" >&2'.format(node.subdag_file))
                deps = self._dep_clause(node, var_for_node_id)
                lines.append("{}=$(sbatch{} --wrap=\"bash {}\" | awk '{{print $4}}')".format(
                    var, deps, node.subdag_file))
            else:
                sub = node.job.get_sub_file()
                if sub is None:
                    raise RuntimeError(
                        "Slurm: node {} has no sbatch script".format(node.name))
                # Per-node variable opts get exported via --export=ALL,VAR=val
                export_args = ""
                if node.macros:
                    kvs = ",".join("SLURM_VAR_{}={}".format(
                        re.sub(r"\W+", "_", k).upper(), v)
                        for k, v in node.macros.items())
                    export_args = " --export=ALL,{}".format(kvs)
                deps = self._dep_clause(node, var_for_node_id)
                retry_clause = ""
                if node.retry:
                    retry_clause = " --requeue"
                lines.append("{}=$(sbatch{}{}{} {} | awk '{{print $4}}')".format(
                    var, deps, export_args, retry_clause, sub))
                lines.append('echo "Submitted {} as ${{{}}}"'.format(node.name, var))

            # SCRIPT POST -- a separate sbatch with afterany dependency so
            # the post-script runs regardless of success / failure.
            for j, (exe, args) in enumerate(post_by_name.get(node.name, [])):
                post_var = "{}_post_{}".format(var, j)
                lines.append("# SCRIPT POST for {}: {} {}".format(node.name, exe, args))
                lines.append(
                    "{}=$(sbatch --dependency=afterany:${{{}}} --wrap=\"{} {}\" "
                    "| awk '{{print $4}}')".format(post_var, var, exe, args.rstrip())
                )
                lines.append('echo "Post-script for {} as ${{{}}}"'.format(node.name, post_var))

        # ABORT-DAG-ON -- block waiting for the named job, then if its
        # exit code matches, scancel everything else and exit with the
        # requested return value.  Scheduled at the end of the driver
        # (after all sbatch calls have been issued) so we have all jobids.
        if dag.abort_on:
            lines.append("")
            lines.append("# ABORT-DAG-ON checks: monitor the named jobs and abort the workflow")
            lines.append("# if any of them returns the matching exit code.")
            for name, exit_code, return_value in dag.abort_on:
                if name not in var_for_node_name:
                    lines.append("# (skipped abort-on for unknown node {})".format(name))
                    continue
                target_var = var_for_node_name[name]
                lines.append("(")
                lines.append("    sleep_until_finished_var=${{{}}}".format(target_var))
                lines.append('    while squeue -j "${sleep_until_finished_var}" -h '
                             '-o "%i" 2>/dev/null | grep -q .; do sleep 30; done')
                lines.append('    code=$(sacct -j "${sleep_until_finished_var}" -X '
                             '--format=ExitCode --noheader | head -1 | awk -F: '
                             "'{print $1}')")
                lines.append('    if [[ "${{code}}" -eq {} ]]; then'.format(exit_code))
                lines.append('        echo "ABORT-DAG-ON: node {} returned exit ${{code}};'
                             ' scancelling remaining jobs and exiting {}" >&2'
                             .format(name, return_value))
                lines.append('        scancel ' + ' '.join(
                    '${{{}}}'.format(v) for v in var_for_node_id.values() if v != target_var
                ))
                lines.append('        exit {}'.format(return_value))
                lines.append('    fi')
                lines.append(") &")
            lines.append("wait")

        # DOT directive -- best-effort: emit a graphviz file describing the
        # dependency graph, since Slurm has no native equivalent.
        if dag.dot_file is not None:
            lines.append("")
            lines.append("# DOT visualisation requested by DAG; written to {}".format(dag.dot_file))
            lines.append("cat <<'__DOT_EOF__' > '{}'".format(dag.dot_file))
            lines.append("digraph workflow {")
            for node in order:
                lines.append('  "{}";'.format(node.name))
            for node in order:
                for parent in node.parents:
                    lines.append('  "{}" -> "{}";'.format(parent.name, node.name))
            lines.append("}")
            lines.append("__DOT_EOF__")

        # Escape-hatch raw directives -- emit each as a comment so the
        # information is preserved (these are usually condor-specific and
        # don't have a Slurm equivalent).
        if dag.extra_directives:
            lines.append("")
            lines.append("# Original DAG-language directives preserved as comments:")
            for line in dag.extra_directives:
                lines.append("#   " + line.rstrip("\n"))

        text = "\n".join(lines) + "\n"
        with open(path, "w") as fh:
            fh.write(text)
        try:
            os.chmod(path, 0o755)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Post-emission append hooks.
    #
    # For backends that emit a single DAG file (HTCondor / glue) the
    # default ``WorkflowBackend._append_to_output`` is fine -- it just
    # appends a ``SCRIPT POST ...\n`` line to the .dag and DAGMan picks
    # it up.  For Slurm the .sh driver is a bash program; we can't just
    # append a foreign DAG-language line to it.  So if the caller is
    # adding control logic *after* ``write_concrete_dag()`` we re-emit
    # the whole driver, picking up the new state captured on ``dag``.
    # ------------------------------------------------------------------
    def _reemit(self, dag):
        # Re-run emit_dag on the same target.  We can do this safely
        # because ``dag`` already holds the updated state.
        self.emit_dag(dag, dag.dag_file)

    def append_script_pre(self, dag, name, exe, args_str):
        self._reemit(dag)

    def append_script_post(self, dag, name, exe, args_str):
        self._reemit(dag)

    def append_abort_on(self, dag, name, exit_code, return_value):
        self._reemit(dag)

    def append_dot_file(self, dag, path):
        self._reemit(dag)

    def append_extra_directive(self, dag, line):
        self._reemit(dag)

    @staticmethod
    def _dep_clause(node, var_for_node):
        if not node.parents:
            return ""
        ids = ":".join("${" + var_for_node[id(p)] + "}" for p in node.parents if id(p) in var_for_node)
        if not ids:
            return ""
        return " --dependency=afterok:" + ids

    @staticmethod
    def _topological_sort(nodes):
        # Kahn's algorithm
        in_edges = {id(n): set(id(p) for p in n.parents) for n in nodes}
        node_by_id = {id(n): n for n in nodes}
        out = []
        ready = [n for n in nodes if not in_edges[id(n)]]
        while ready:
            n = ready.pop(0)
            out.append(n)
            for m in nodes:
                if id(n) in in_edges[id(m)]:
                    in_edges[id(m)].remove(id(n))
                    if not in_edges[id(m)]:
                        ready.append(m)
        if len(out) != len(nodes):
            # Cycle, just emit in input order
            return list(nodes)
        return out

    @staticmethod
    def _coerce_mem(value):
        # Accept "2048M", "2G", "1024", 1024
        s = str(value).strip()
        # Condor sometimes uses just numbers (interpreted as MB); Slurm uses M/G suffix.
        if re.fullmatch(r"\d+", s):
            return s + "M"
        return s

    @staticmethod
    def _coerce_time(minutes):
        try:
            m = int(minutes)
        except (TypeError, ValueError):
            return str(minutes)
        h, mm = divmod(m, 60)
        return "{}:{:02d}:00".format(h, mm)

    @staticmethod
    def _unquote(s):
        s = str(s)
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
            s = s[1:-1]
        return s


# ===========================================================================
# Backend registry & selection
# ===========================================================================

# Registry of backend instances, keyed by name.
_BACKENDS = {}
_ACTIVE_BACKEND_NAME = None


def register_backend(backend):
    """Register a :class:`WorkflowBackend` instance.

    Subsequent calls to :func:`set_backend` (and the auto-detection path) can
    reference *backend* by its ``name`` attribute.
    """
    if backend.name is None:
        raise ValueError("backend instance must have a non-None .name attribute")
    _BACKENDS[backend.name] = backend


def set_backend(name):
    """Select the active backend by name.  Raises ``KeyError`` if unknown."""
    if name not in _BACKENDS:
        raise KeyError(
            "Unknown workflow backend: {!r}.  Registered backends: {}".format(
                name, sorted(_BACKENDS.keys())
            )
        )
    global _ACTIVE_BACKEND_NAME
    _ACTIVE_BACKEND_NAME = name


def get_backend():
    """Return the active :class:`WorkflowBackend` instance.

    Raises :class:`RuntimeError` if no backend has been selected and none is
    available for auto-selection.
    """
    if _ACTIVE_BACKEND_NAME is None:
        raise RuntimeError(
            "No workflow backend is selected.  Install one of "
            "`htcondor` or `lscsoft-glue`, or call set_backend('slurm') / "
            "set_backend('your_backend_name')."
        )
    return _BACKENDS[_ACTIVE_BACKEND_NAME]


def current_backend_name():
    """Return the name of the active backend, or ``None`` if not selected."""
    return _ACTIVE_BACKEND_NAME


def _auto_select_backend():
    # Honor explicit override via environment variable
    env_choice = os.environ.get("RIFT_DAG_BACKEND", "auto").lower()
    if env_choice not in ("auto", "", "none"):
        if env_choice in _BACKENDS:
            set_backend(env_choice)
            return
        else:
            print(
                "[dag_utils_generic] RIFT_DAG_BACKEND={!r} not registered; "
                "falling back to auto-detection".format(env_choice),
                file=sys.stderr,
            )
    # Auto: prefer HTCondor python bindings, then glue.pipeline.
    for name in ("htcondor", "glue"):
        if name in _BACKENDS:
            try:
                set_backend(name)
                return
            except Exception:
                pass


# Register the bundled backends.
#
# We *always* register HTCondorBackend and SlurmBackend because both have a
# pure-python emission path with no library dependency (HTCondor falls back
# to a built-in submit-file text renderer when ``htcondor.Submit`` isn't
# available; Slurm only emits shell text).  GluePipelineBackend is the
# exception: its emit_* paths construct real glue.pipeline objects, so we
# can only register it when glue is actually importable.
try:
    register_backend(HTCondorBackend())
except Exception as _exc:
    print(
        "[dag_utils_generic] WARNING: could not register HTCondorBackend: {}"
        .format(_exc),
        file=sys.stderr,
    )
if GluePipelineBackend.is_available():
    try:
        register_backend(GluePipelineBackend())
    except Exception:
        pass
register_backend(SlurmBackend())

_auto_select_backend()


# ===========================================================================
# Public factories (preserve historical names) + pipeline namespace shim
# ===========================================================================

def CondorDAGJob(universe="vanilla", executable=None):
    """Return a backend-neutral job container.

    Despite the legacy name, the returned object is *not* Condor-specific; it
    just exposes the historical ``glue.pipeline.CondorDAGJob`` API.  The
    actual submit artefact emitted by :meth:`_GenericJob.write_sub_file` is
    determined by the active :class:`WorkflowBackend`.
    """
    return _GenericJob(universe=universe, executable=executable)


def CondorDAG(log=None):
    return _GenericDAG(log=log)


def CondorDAGNode(job):
    return _GenericNode(job)


def CondorDAGManJob(dag_file):
    return _GenericManJob(dag_file)


# Expose a ``pipeline``-flavored namespace so consumers that previously did
# ``from glue import pipeline`` can switch to
# ``from RIFT.misc.dag_utils_generic import pipeline`` with no other changes.
class _PipelineNamespace(object):
    CondorDAGJob = staticmethod(CondorDAGJob)
    CondorDAG = staticmethod(CondorDAG)
    CondorDAGNode = staticmethod(CondorDAGNode)
    CondorDAGManJob = staticmethod(CondorDAGManJob)


pipeline = _PipelineNamespace()


# Legacy module-level constant.  Kept for any external code that might check
# it (e.g. tests).  Set lazily so it reflects the active backend rather than
# a static "auto-detected at import time" value.
def _legacy_BACKEND():
    return _ACTIVE_BACKEND_NAME


_BACKEND = _ACTIVE_BACKEND_NAME  # snapshot for backwards-compat



# ---------------------------------------------------------------------------
# Ported write_*_sub helpers
# ---------------------------------------------------------------------------
#
# Everything below is the original logic from RIFT.misc.dag_utils, copied
# verbatim except that ``pipeline.CondorDAGJob`` / ``pipeline.CondorDAG`` /
# ``pipeline.CondorDAGNode`` / ``pipeline.CondorDAGManJob`` references have
# been rewritten to use the backend-neutral classes defined above.  This means
# every helper here works under both the htcondor python bindings backend and
# the glue.pipeline fallback backend.
# ---------------------------------------------------------------------------

def _nonworker_extra_requirements():
    """Extra HTCondor requirements for LOCAL (non-worker) jobs, from $RIFT_REQUIRE_NONWORKER.

    Counterpart to RIFT_BOOLEAN_LIST (which targets REMOTE workers, ILE/CIP). The local jobs
    (convert/test/consolidate/puff/join/...) run flock_local and read+write absolute /home
    paths with NO file transfer, so on a pool whose execute points may lack /home they must be
    pinned to NFS-/home nodes. e.g. RIFT_REQUIRE_NONWORKER='EPNFS' -> appends '(EPNFS =?= TRUE)'
    to their requirements (comma-separated for multiple). Read at DAG-build time, so it is
    durable through `asimov manage submit` / the asimov daemon.
    """
    val = os.environ.get('RIFT_REQUIRE_NONWORKER', '').strip()
    if not val:
        return []
    return ['{} =?= TRUE'.format(x.strip()) for x in val.split(',') if x.strip()]


def write_integrate_likelihood_extrinsic_grid_sub(tag='integrate', exe=None, log_dir=None, ncopies=1, **kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over
    extrinsic parameters.
    Like the other case (below), but modified to use the sim_xml
    and loop over 'event'

    Inputs:
        - 'tag' is a string to specify the base name of output files. The output
          submit file will be named tag.sub, and the jobs will write their
          output to tag-ID.out, tag-ID.err, tag.log, where 'ID' is a unique
          identifier for each instance of a job run from the sub file.
        - 'cache' is the path to a cache file which gives the location of the
          data to be analyzed.
        - 'sim' is the path to the XML file with the grid
        - 'channelH1/L1/V1' is the channel name to be read for each of the
          H1, L1 and V1 detectors.
        - 'psdH1/L1/V1' is the path to an XML file specifying the PSD of
          each of the H1, L1, V1 detectors.
        - 'ncopies' is the number of runs with identical input parameters to
          submit per condor 'cluster'

    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """

    assert len(kwargs["psd_file"]) == len(kwargs["channel_name"])

    exe = exe or which("integrate_likelihood_extrinsic")
    ile_job = CondorDAGJob(universe="vanilla", executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if "output_file" in kwargs and kwargs["output_file"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["output_file"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
        del kwargs["output_file"]
        if "save_samples" in kwargs and kwargs["save_samples"] is True:
            ile_job.add_opt("save-samples", None)
            del kwargs["save_samples"]

    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    #
    # Macro based options
    #
    ile_job.add_var_opt("event")

    if default_resolved_env:
        ile_job.add_condor_cmd('environment', default_resolved_env)
    else:
        ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', '2048M')

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")
        
    

    ###
    ### SUGGESTION FROM STUART (for later)
    # request_memory = ifthenelse( (LastHoldReasonCode=!=34 && LastHoldReasonCode=!=26), InitialRequestMemory, int(1.5 * NumJobStarts * MemoryUsage) )
    # periodic_release = ((HoldReasonCode =?= 34) || (HoldReasonCode =?= 26))
    # This will automatically release a job that is put on hold for using too much memory with a 50% increased memory request each tim.e


    return ile_job, ile_sub_name


# FIXME: Keep in sync with arguments of integrate_likelihood_extrinsic
def write_integrate_likelihood_extrinsic_sub(tag='integrate', exe=None, log_dir=None, ncopies=1, **kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over
    extrinsic parameters.

    Inputs:
        - 'tag' is a string to specify the base name of output files. The output
          submit file will be named tag.sub, and the jobs will write their
          output to tag-ID.out, tag-ID.err, tag.log, where 'ID' is a unique
          identifier for each instance of a job run from the sub file.
        - 'cache' is the path to a cache file which gives the location of the
          data to be analyzed.
        - 'coinc' is the path to a coincident XML file, from which masses and
          times will be drawn FIXME: remove this once it's no longer needed.
        - 'channelH1/L1/V1' is the channel name to be read for each of the
          H1, L1 and V1 detectors.
        - 'psdH1/L1/V1' is the path to an XML file specifying the PSD of
          each of the H1, L1, V1 detectors.
        - 'ncopies' is the number of runs with identical input parameters to
          submit per condor 'cluster'

    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """

    assert len(kwargs["psd_file"]) == len(kwargs["channel_name"])

    exe = exe or which("integrate_likelihood_extrinsic")
    ile_job = CondorDAGJob(universe="vanilla", executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if "output_file" in kwargs and kwargs["output_file"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["output_file"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
        del kwargs["output_file"]
        if "save_samples" in kwargs and kwargs["save_samples"] is True:
            ile_job.add_opt("save-samples", None)
            del kwargs["save_samples"]

    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    #
    # Macro based options
    #
    ile_job.add_var_opt("mass1")
    ile_job.add_var_opt("mass2")

    if default_resolved_env:
        ile_job.add_condor_cmd('environment', default_resolved_env)
    else:
        ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', '2048M')
    
    return ile_job, ile_sub_name

def write_result_coalescence_sub(tag='coalesce', exe=None, log_dir=None, output_dir="./", use_default_cache=True):
    """
    Write a submit file for launching jobs to coalesce ILE output
    """

    exe = exe or which("ligolw_sqlite")
    sql_job = CondorDAGJob(universe="vanilla", executable=exe)

    sql_sub_name = tag + '.sub'
    sql_job.set_sub_file(sql_sub_name)

    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    sql_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    sql_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    sql_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if use_default_cache:
        sql_job.add_opt("input-cache", "ILE_$(macromassid).cache")
    else:
        sql_job.add_arg("$(macrofiles)")
    #sql_job.add_arg("*$(macromassid)*.xml.gz")
    sql_job.add_opt("database", "ILE_$(macromassid).sqlite")
    #if os.environ.has_key("TMPDIR"):
        #tmpdir = os.environ["TMPDIR"]
    #else:
        #print >>sys.stderr, "WARNING, TMPDIR environment variable not set. Will default to /tmp/, but this could be dangerous."
        #tmpdir = "/tmp/"
    tmpdir = "/dev/shm/"
    sql_job.add_opt("tmp-space", tmpdir)
    sql_job.add_opt("verbose", None)

    if default_resolved_env:
        sql_job.add_condor_cmd('environment', default_resolved_env)
    else:
        sql_job.add_condor_cmd('getenv', default_getenv_value)
    sql_job.add_condor_cmd('request_memory', '1024')
    
    return sql_job, sql_sub_name

def write_posterior_plot_sub(tag='plot_post', exe=None, log_dir=None, output_dir="./"):
    """
    Write a submit file for launching jobs to coalesce ILE output
    """

    exe = exe or which("plot_like_contours")
    plot_job = CondorDAGJob(universe="vanilla", executable=exe)

    plot_sub_name = tag + '.sub'
    plot_job.set_sub_file(plot_sub_name)

    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    plot_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    plot_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    plot_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    plot_job.add_opt("show-points", None)
    plot_job.add_opt("dimension1", "mchirp")
    plot_job.add_opt("dimension2", "eta")
    plot_job.add_opt("input-cache", "ILE_all.cache")
    plot_job.add_opt("log-evidence", None)

    plot_job.add_condor_cmd('getenv', default_getenv_value)
    plot_job.add_condor_cmd('request_memory', '1024')
    
    return plot_job, plot_sub_name

def write_tri_plot_sub(tag='plot_tri', injection_file=None, exe=None, log_dir=None, output_dir="./"):
    """
    Write a submit file for launching jobs to coalesce ILE output
    """

    exe = exe or which("make_triplot")
    plot_job = CondorDAGJob(universe="vanilla", executable=exe)

    plot_sub_name = tag + '.sub'
    plot_job.set_sub_file(plot_sub_name)

    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    plot_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    plot_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    plot_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    plot_job.add_opt("output", "ILE_triplot_$(macromassid).png")
    if injection_file is not None:
        plot_job.add_opt("injection", injection_file)
    plot_job.add_arg("ILE_$(macromassid).sqlite")

    plot_job.add_condor_cmd('getenv', default_getenv_value)
    #plot_job.add_condor_cmd('request_memory', '2048M')
    
    return plot_job, plot_sub_name

def write_1dpos_plot_sub(tag='1d_post_plot', exe=None, log_dir=None, output_dir="./"):
    """
    Write a submit file for launching jobs to coalesce ILE output
    """

    exe = exe or which("postprocess_1d_cumulative")
    plot_job = CondorDAGJob(universe="vanilla", executable=exe)

    plot_sub_name = tag + '.sub'
    plot_job.set_sub_file(plot_sub_name)

    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    plot_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    plot_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    plot_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    plot_job.add_opt("save-sampler-file", "ILE_$(macromassid).sqlite")
    plot_job.add_opt("disable-triplot", None)
    plot_job.add_opt("disable-1d-density", None)

    plot_job.add_condor_cmd('getenv', default_getenv_value)
    plot_job.add_condor_cmd('request_memory', '2048M')
    
    return plot_job, plot_sub_name


def write_CIP_single_iteration_subdag(cip_worker_job,it,unique_postfix,subdag_dir,n_retries=3,n_explode=1):
    # Assume subdag_dir exists, we will append onto filename
    dag = CondorDAG(log=os.getcwd())
    for indx in range(n_explode):
        worker_node =CondorDAGNode(cip_worker_job)
        worker_node.add_macro("macroiteration", it)
        worker_node.add_macro("macroiterationnext", it+1)
        worker_node.set_category("CIP_worker")
        worker_node.set_retry(n_retries)
        dag.add_node(worker_node)
    dag_name=subdag_dir+"/subdag_CIP_{}".format(unique_postfix)
    dag.set_dag_file(dag_name)
    dag.write_concrete_dag()
    return dag_name + ".dag"



def write_CIP_sub(tag='integrate', exe=None, input_net='all.net',output='output-ILE-samples',universe="vanilla",out_dir=None,log_dir=None, use_eos=False,ncopies=1,arg_str=None,request_memory=8192,request_memory_flex=False,request_gpus=0,require_gpus=None, arg_vals=None, no_grid=False,request_disk=False, transfer_files=None,transfer_output_files=None,use_singularity=False,use_osg=False,use_oauth_files=False,use_simple_osg_requirements=False,singularity_image=None,max_runtime_minutes=None,condor_commands=None,**kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over intrinsic parameters.

    Inputs:
    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """

    if use_singularity and (singularity_image == None)  :
        print(" FAIL : Need to specify singularity_image to use singularity ")
        sys.exit(0)
    if use_singularity and (transfer_files == None)  :
        print(" FAIL : Need to specify transfer_files to use singularity at present!  (we will append the prescript; you should transfer any PSDs as well as the grid file ")
        sys.exit(0)

    singularity_image_used = "{}".format(singularity_image) # make copy
    extra_files = []
    # Container family manifest support.  CIP is CPU-only: it requests NO GPU, so a
    # per-capability $$()/ifThenElse selection cannot resolve on its matched slot
    # (no capability attribute -> the $$ "cannot expand" -> HOLD).  CIP needs no GPU
    # and no arch-specific image, so it uses a SINGLE fixed container = the manifest
    # fallback (CPU-safe) image on BOTH the legacy and container-universe paths.
    singularity_is_family = False
    singularity_container_universe = False
    singularity_container_image_select = None
    singularity_fallback_runtime = None
    if singularity_image and is_container_manifest(singularity_image):
        singularity_is_family = True
        _manifest = load_container_manifest(singularity_image)
        if use_singularity and request_gpus and _manifest["cpu_image"]:
            raise ContainerManifestError(
                "GPU CIP requires an independent image via --cip-singularity-image "
                "when the ILE family defines cpu_image"
            )
        singularity_container_universe = bool(use_singularity and os.environ.get('RIFT_CONTAINER_UNIVERSE'))
        if singularity_container_universe:
            # container_image = the fallback image URL verbatim (container universe
            # fetches it); request_gpu=False -> single image, no $$() selection.
            singularity_container_image_select = build_container_image_select(_manifest, request_gpu=False)
        else:
            # legacy: MY.SingularityImage = the single fallback (quoted in the image
            # block below); transfer just that one image if it is an osdf URL.
            singularity_fallback_runtime, _fb_transfer = build_fallback_single_image(_manifest)
            if _fb_transfer:
                extra_files += [_fb_transfer]
    elif singularity_image:
        if 'osdf:' in singularity_image:
            singularity_image_used  = "./{}".format(singularity_image.split('/')[-1])
            extra_files += [singularity_image]

    exe = exe or which("util_ConstructIntrinsicPosterior_GenericCoordinates.py")
    if use_singularity:
        exe_base = os.path.basename(exe)
#        path_split = exe.split("/")
#        print((" Executable: name breakdown ", path_split, " from ", exe))
        singularity_base_exe_path = "/usr/bin/"  # should not hardcode this ...!
        if 'SINGULARITY_BASE_EXE_DIR_HYPERPIPE' in list(os.environ.keys()) : # allow a DIFFERENT exe to be used here for hyperpipe : CIP used for remote
            singularity_base_exe_path = os.environ['SINGULARITY_BASE_EXE_DIR_HYPERPIPE']
        elif 'SINGULARITY_BASE_EXE_DIR' in list(os.environ.keys()) :
            singularity_base_exe_path = os.environ['SINGULARITY_BASE_EXE_DIR']
        exe=singularity_base_exe_path + exe_base
        if exe_base == 'true':  # special universal path for /bin/true, don't override it!
            exe = "/usr/bin/true"
    # Container universe (opt-in) runs the job inside container_image directly.
    ile_job = CondorDAGJob(universe=("container" if singularity_container_universe else universe), executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies


    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')

    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    # Add options en mass, by brute force
    #
    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#    ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line

    ile_job.add_opt("fname", input_net)
    ile_job.add_opt("fname-output-samples", out_dir+"/"+output)
    ile_job.add_opt("fname-output-integral", out_dir+"/"+output)

    #
    # Macro based options.
    #     - select EOS from list (done via macro)
    #     - pass spectral parameters
    #
#    ile_job.add_var_opt("event")
    if use_eos:
        ile_job.add_var_opt("using-eos")


    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if "fname_output_samples" in kwargs and kwargs["fname_output_samples"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["fname_output_samples"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
    if "fname_output_integral" in kwargs and kwargs["fname_output_integral"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["fname_output_integral"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))

    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    if not use_osg:
        if default_resolved_env:
            ile_job.add_condor_cmd('environment', default_resolved_env)
        else:
            ile_job.add_condor_cmd('getenv', default_getenv_value)
    if not isinstance(request_gpus, int) or request_gpus < 0:
        raise ValueError("CIP request_gpus must be a nonnegative integer")
    if request_gpus:
        ile_job.add_condor_cmd('request_gpus', str(request_gpus))
        ile_job.add_condor_cmd('request_cpus', '1')
        if require_gpus:
            ile_job.add_condor_cmd('require_gpus', str(require_gpus))
    elif require_gpus:
        raise ValueError("CIP require_gpus needs a positive GPU request")
    if not(request_memory_flex):
        ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 
    if request_memory_flex:
        ile_job.add_condor_cmd("MY.InitialRequestMemory",str(request_memory))
        ile_job.add_condor_cmd('periodic_release', "HoldReasonCode =?= 34")
        ile_job.add_condor_cmd('request_memory',  'ifthenelse( LastHoldReasonCode=!=34, InitialRequestMemory, int(1.5 * MemoryUsage) )')
    if not(request_disk is False):
        ile_job.add_condor_cmd('request_disk', str(request_disk)) 
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements = []
    if use_singularity:
        # Compare to https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
        ile_job.add_condor_cmd('request_CPUs', str(1))
        ile_job.add_condor_cmd('transfer_executable', 'False')
        if singularity_container_universe:
            # CPU-only CIP: a SINGLE fixed container (the fallback image) -- no
            # capability $$() selection (a CPU slot can't resolve it).  No
            # MY.SingularityImage / MY.SingularityBindCVMFS.
            ile_job.add_condor_cmd("container_image", singularity_container_image_select)
        else:
            ile_job.add_condor_cmd("MY.SingularityBindCVMFS", 'True')
            if singularity_is_family:
                # CPU-only CIP -> single fixed (quoted) fallback image, NOT the
                # family capability selection (a CPU slot can't resolve it).  A
                # bare/unquoted path is a ClassAd parse error, so quote it.
                ile_job.add_condor_cmd("MY.SingularityImage", '"' + singularity_fallback_runtime + '"')
            else:
                ile_job.add_condor_cmd("MY.SingularityImage", '"' + singularity_image_used + '"')
        requirements.append("HAS_SINGULARITY=?=TRUE")

    if use_oauth_files:
        # we are using some authentication to retrieve files from the file transfer list, for example, from distributed hosts, not just submit. eg urls provided
            ile_job.add_condor_cmd('use_oauth_services',use_oauth_files)
    if use_osg:
           # avoid black-holing jobs to specific machines that consistently fail. Uses history attribute for ad
           #    https://htcondor.readthedocs.io/en/latest/classad-attributes/job-classad-attributes.html
           ile_job.add_condor_cmd('periodic_release','((HoldReasonCode == 45) && (HoldReasonSubCode == 0)) || (HoldReasonCode == 13)')
           ile_job.add_condor_cmd('job_machine_attrs','Machine')
           ile_job.add_condor_cmd('job_machine_attrs_history_length','4')
#           for indx in [1,2,3,4]:
#               requirements.append("TARGET.GLIDEIN_ResourceName=!=MY.MachineAttrGLIDEIN_ResourceName{}".format(indx))
           if "OSG_DESIRED_SITES" in os.environ:
               ile_job.add_condor_cmd('+DESIRED_SITES',os.environ["OSG_DESIRED_SITES"])
           if "OSG_UNDESIRED_SITES" in os.environ:
               ile_job.add_condor_cmd('+UNDESIRED_SITES',os.environ["OSG_UNDESIRED_SITES"])
           # Some options to automate restarts, acts on top of RETRY in dag
    if use_singularity or use_osg:
            # Set up file transfer options
           ile_job.add_condor_cmd("when_to_transfer_output",'ON_EXIT')

           # Stream log info
           if not ('RIFT_NOSTREAM_LOG' in os.environ) and 'RIFT_NOSTREAM_LOG_CIP' not in os.environ:
               ile_job.add_condor_cmd("stream_error",'True')
               ile_job.add_condor_cmd("stream_output",'True')

    if use_osg and ( 'RIFT_BOOLEAN_LIST' in os.environ):
        extra_requirements = [ "{} =?= TRUE".format(x) for x in os.environ['RIFT_BOOLEAN_LIST'].split(',')]
        requirements += extra_requirements

    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # Stream log info: always stream CIP error, it is a critical bottleneck (opt out: RIFT_NOSTREAM_LOG_CIP)
    if 'RIFT_NOSTREAM_LOG_CIP' not in os.environ:
        ile_job.add_condor_cmd("stream_error",'True')
        ile_job.add_condor_cmd("stream_output",'True')

    # Shared local images require an explicit local-pool opt-in for CIP too.
    if os.environ.get('RIFT_CIP_FLOCK_LOCAL', '').lower() in ('1', 'true'):
        ile_job.add_condor_cmd('MY.flock_local', 'true')
    if os.environ.get('RIFT_CIP_POOLS'):
        pools = os.environ['RIFT_CIP_POOLS']
        if not all(c.isalnum() or c in '_,-' for c in pools):
            raise ValueError('RIFT_CIP_POOLS must be a comma-separated pool list')
        ile_job.add_condor_cmd('MY.POOLS', '"{}"'.format(pools))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")
        
    if not transfer_files is None:
        if not isinstance(transfer_files, list):
            fname_str=transfer_files + ' '.join(extra_files)
        else:
            fname_str = ','.join(transfer_files + extra_files)
        fname_str=fname_str.strip()
        ile_job.add_condor_cmd('transfer_input_files', fname_str)
        ile_job.add_condor_cmd('should_transfer_files','YES')

    # Periodic remove: kill jobs running longer than max runtime
    # https://stackoverflow.com/questions/5900400/maximum-run-time-in-condor
    if not(max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60*max_runtime_minutes)
        ile_job.add_condor_cmd('periodic_remove', remove_str)


    ###
    ### SUGGESTION FROM STUART (for later)
    # request_memory = ifthenelse( (LastHoldReasonCode=!=34 && LastHoldReasonCode=!=26), InitialRequestMemory, int(1.5 * NumJobStarts * MemoryUsage) )
    # periodic_release = ((HoldReasonCode =?= 34) || (HoldReasonCode =?= 26))
    # This will automatically release a job that is put on hold for using too much memory with a 50% increased memory request each tim.e
    if condor_commands is not None:
        for cmd, value in condor_commands.items():
            ile_job.add_condor_cmd(cmd, value)


    return ile_job, ile_sub_name


def write_puff_sub(tag='puffball', exe=None, base=None,input_net='output-ILE-samples',output='puffball',universe="vanilla",out_dir=None,log_dir=None, use_eos=False,ncopies=1,arg_str=None,request_memory=1024,arg_vals=None, no_grid=False,extra_text='',**kwargs):
    """
    Perform puffball calculation 
    Inputs:
    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """

    exe = exe or which("util_ParameterPuffball.py")
    # Create executable if needed  (using extra_text as flag for now)
    base_str = ''
    if len(extra_text) > 0:
        if not (base is None):
            base_str = ' ' + base +"/"

        cmdname = "puff_sub.sh"
        
        with open(cmdname,'w') as f:        
            f.write("#! /usr/bin/env bash\n")
            f.write(extra_text+"\n")
            extra_args = ''
            f.write( exe +  " $@  \n")

        st = os.stat(cmdname)
        import stat
        os.chmod(cmdname, st.st_mode | stat.S_IEXEC)

        exe = base_str + "puff_sub.sh"


    
    ile_job = CondorDAGJob(universe=universe, executable=exe)
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    # Add options en mass, by brute force
    #
    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line

    if not(input_net is None):
        ile_job.add_opt("inj-file", input_net)   # using this double-duty for FETCH, other use cases
    if not(output is None):
        ile_job.add_opt("inj-file-out", output)


    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    if default_resolved_env:
        ile_job.add_condor_cmd('environment', default_resolved_env)
    else:
        ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")
        
    
    return ile_job, ile_sub_name


def write_ILE_sub_simple(tag='integrate', exe=None, log_dir=None, use_eos=False,simple_unique=False,ncopies=1,arg_str=None,request_memory=4096,request_gpu=False,request_cross_platform=False,request_disk=False,arg_vals=None, transfer_files=None,transfer_output_files=None,use_singularity=False,use_osg=False,use_simple_osg_requirements=False,singularity_image=None,use_cvmfs_frames=False,use_oauth_files=False,frames_dir=None,cache_file=None,fragile_hold=False,max_runtime_minutes=None,condor_commands=None,ile_profiles=False,**kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over intrinsic parameters.

    Inputs:
        - ile_profiles: opt in to the container family's per-entry ile_exe/request_memory,
          selected per matched machine (GPU jobs only).  Never for jobs whose downstream
          consumer depends on which executable ran (ILE_extr).
    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """
    if use_singularity and (singularity_image == None)  :
        print(" FAIL : Need to specify singularity_image to use singularity ")
        sys.exit(0)
    if use_singularity and (frames_dir == None)  and (cache_file == None) :
        print(" FAIL : Need to specify frames_dir or cache_file to use singularity (at present) ")
        sys.exit(0)
    if use_singularity and (transfer_files == None)  :
        print(" FAIL : Need to specify transfer_files to use singularity at present!  (we will append the prescript; you should transfer any PSDs as well as the grid file ")
        sys.exit(0)

    singularity_image_used = "{}".format(singularity_image) # make copy
    extra_files = []
    # Container family manifest support: if singularity_image points at a
    # .yaml/.yml manifest, build an expression-valued MY.SingularityImage plus a
    # selective ($$()) transfer entry and a require_gpus capability floor.  A
    # plain .sif / osdf:// value keeps the legacy single-image behavior below.
    singularity_is_family = False
    singularity_container_universe = False
    singularity_container_image_select = None
    singularity_runtime_select = False
    singularity_inner_exe = None
    singularity_image_expr = None
    singularity_transfer_expr = None
    singularity_require_gpus_floor = None
    ile_profiles_active = False
    ile_profiles_defined = False
    if singularity_image and is_container_manifest(singularity_image):
        singularity_is_family = True
        _manifest = load_container_manifest(singularity_image)
        # Per-host ILE profiles: executable + memory chosen at match time from the
        # same branch as the image.  GPU jobs only (a CPU slot has no capability
        # attribute to select on).
        ile_profiles_defined = bool(use_singularity and has_ile_profiles(_manifest))
        ile_profiles_active = bool(ile_profiles_defined and ile_profiles and request_gpu)
        if ile_profiles_active and current_backend_name() not in ('htcondor', 'glue'):
            raise ContainerManifestError(
                "container family ILE profiles need HTCondor match-time ($$) substitution; "
                "backend '{}' cannot provide it".format(current_backend_name()))
        if ile_profiles_defined and ile_profiles and not request_gpu:
            print(" WARNING: container family ILE profiles ignored for a job that requests no GPU ")
        if request_gpu:
            singularity_image_expr = build_singularity_image_expr(_manifest)
            singularity_transfer_expr = build_transfer_input_expr(_manifest)
            singularity_require_gpus_floor = build_require_gpus_floor(_manifest)
        else:
            cpu_runtime, singularity_transfer_expr = build_fallback_single_image(_manifest)
            singularity_image_expr = f'"{cpu_runtime}"'
        # OSG-safe alternative (opt-in: RIFT_CONTAINER_UNIVERSE).  The execute-side
        # ifThenElse MY.SingularityImage below works on the CIT-local pool but
        # OSPool glidein pilots read SingularityImage as a LITERAL string and hold
        # the job.  Container universe with container_image = $$([...]) instead
        # uses HTCondor match-time machine-ad substitution: the schedd resolves it
        # to a literal image before the job reaches the EP.  $$ in container_image
        # is HTCondor's documented per-GPU-capability selection, and works on both
        # CIT-local and OSPool.  Requires use_singularity.
        singularity_container_universe = bool(use_singularity and os.environ.get('RIFT_CONTAINER_UNIVERSE'))
        if singularity_container_universe:
            # request_gpu gates per-capability selection vs a single fixed
            # container: a job that requests no GPU matches a slot with no GPU
            # capability, so a $$() capability expression cannot resolve (it
            # holds the job) -- collapse to the single fallback image instead.
            singularity_container_image_select = build_container_image_select(_manifest, request_gpu=request_gpu)
        else:
            # Older OSG-safe fallback (opt-in): run a wrapper on the bare execute
            # node that detects the runtime GPU, fetches just that image, and
            # execs the real command under apptainer.  Keep this independent of
            # container universe, which is the preferred OSG path when enabled.
            singularity_runtime_select = bool(use_singularity and request_gpu and os.environ.get('RIFT_CONTAINER_RUNTIME_SELECT'))
            if singularity_runtime_select and ile_profiles_active:
                # The wrapper picks the image after the slot is carved, too late to
                # choose request_memory.
                raise ContainerManifestError(
                    "container family ILE profiles (ile_exe/request_memory) need match-time "
                    "selection; they cannot be combined with RIFT_CONTAINER_RUNTIME_SELECT")
        # Selective transfer: only the matched osdf image is fetched (via the
        # $$() token, which is comma-free so it survives transfer_input_files
        # comma-splitting).  CVMFS/local images are referenced in place and
        # never transferred, so the whole family is never pulled.
        #
        # Container universe needs this token too: its container_image selector
        # names BASENAMES (it may not contain a '/', or condor_submit truncates
        # it -- see build_container_image_select), so the image itself must be
        # delivered by file transfer.  Runtime-select mode self-fetches inside
        # the wrapper. CPU container-universe jobs use a literal fallback image,
        # which condor_submit transfers without a GPU-capability expression.
        if (singularity_transfer_expr and not singularity_runtime_select
                and (request_gpu or not singularity_container_universe)):
            extra_files += [singularity_transfer_expr]
    elif singularity_image:
        if 'osdf:' in singularity_image:
            singularity_image_used  = "./{}".format(singularity_image.split('/')[-1])
            extra_files += [singularity_image]


    exe = exe or which("integrate_likelihood_extrinsic")
    frames_local = None
    if use_singularity:
        exe_base = os.path.basename(exe)
#        print((" Executable: name breakdown ", path_split, " from ", exe))
        singularity_base_exe_path = "/opt/lscsoft/rift/MonteCarloMarginalizeCode/Code/"  # should not hardcode this ...!
        if 'SINGULARITY_BASE_EXE_DIR' in list(os.environ.keys()) :
            singularity_base_exe_path = os.environ['SINGULARITY_BASE_EXE_DIR']
        else:
#            singularity_base_exe_path = "/opt/lscsoft/rift/MonteCarloMarginalizeCode/Code/"  # should not hardcode this ...!
            singularity_base_exe_path = "/usr/bin/"  # should not hardcode this ...!
        exe=singularity_base_exe_path + exe_base
        singularity_inner_exe = exe
        if not(frames_dir is None):
            frames_local = frames_dir.split("/")[-1]
    elif use_osg:  # NOT using singularity!
        if not(frames_dir is None):
            frames_local = frames_dir.split("/")[-1]
        exe = os.path.basename(exe)
        exe_here = 'my_wrapper.sh'
        if transfer_files is None:
            transfer_files = []
        transfer_files += ['../my_wrapper.sh']
        with open(exe_here,'w') as f:
            f.write("#! /bin/bash  \n")
            f.write(r"""
#!/bin/bash
# Modules and scripts run directly from repository
# Note the repo and branch are self-referential ! Not a robust solution long-term
# Exit on failure:
# set -e
export INSTALL_DIR=research-projects-RIT
export ILE_DIR=${INSTALL_DIR}/MonteCarloMarginalizeCode/Code
export PATH=${PATH}:${ILE_DIR}
export PYTHONPATH=${PYTHONPATH}:${ILE_DIR}
export GW_SURROGATE=gwsurrogate
git clone https://git.ligo.org/richard-oshaughnessy/research-projects-RIT.git
pushd ${INSTALL_DIR} 
git checkout temp-RIT-Tides-port_master-GPUIntegration 
popd

ls 
cat local.cache
echo Starting ...
./research-projects-RIT/MonteCarloMarginalizeCode/Code/""" + exe + " $@ \n")
            os.system("chmod a+x "+exe_here)
            exe = exe_here  # update executable


    # Container universe (opt-in) runs the job inside container_image directly;
    # otherwise stay vanilla + (optional) condor singularity.
    ile_job = CondorDAGJob(universe=("container" if singularity_container_universe else "vanilla"), executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    # Add options en mass, by brute force
    #
    # Store real argv, not shell or Condor quoting, until backend emission.
    # Condor and Slurm use different quoting rules for the same literal values.
    ile_job.literal_argv = shlex.split(arg_str)

    #
    # Macro based options.
    #     - select EOS from list (done via macro)
    #     - pass spectral parameters
    #
#    ile_job.add_var_opt("event")
    if use_eos:
        ile_job.add_var_opt("using-eos")


    requirements =[]
    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    if simple_unique:
        uniq_str = "$(macroevent)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    # Add lame initial argument

    if "output_file" in kwargs and kwargs["output_file"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["output_file"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
        del kwargs["output_file"]
        if "save_samples" in kwargs and kwargs["save_samples"] is True:
            ile_job.add_opt("save-samples", None)
            del kwargs["save_samples"]


    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    if cache_file:
        ile_job.add_opt("cache-file",cache_file)

    ile_job.add_var_opt("event")

    if not use_osg:
        ile_job.add_condor_cmd('getenv', default_getenv_value)
    else:
        env_statement="*RIFT*"
        if 'RIFT_GETENV_OSG' in os.environ:
            env_statement = os.environ['RIFT_GETENV_OSG']  # for example use NUMBA_CACHE_DIR=/tmp; see https://git.ligo.org/computing/helpdesk/-/issues/4616
        # special-purpose  environment variable to help tweak remote execution/driver issues
        if 'CUDA_LAUNCH_BLOCKING' in os.environ:
            env_statement+= ",CUDA_LAUNCH_BLOCKING"
        if default_resolved_env:
            new_resolved_env = build_resolved_env(env_statement)
            ile_job.add_condor_cmd('environment', new_resolved_env)
        else:
            ile_job.add_condor_cmd('getenv', env_statement)  # retrieve any RIFT commands -- specifically RIFT_LOWLATENCY
    if ile_profiles_active:
        # ClassAd expression in MB, evaluated against the matched slot
        ile_job.add_condor_cmd('request_memory', build_request_memory_expr(_manifest, request_memory))
    else:
        ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 
    if not(request_disk is False):
        ile_job.add_condor_cmd('request_disk', str(request_disk)) 
    nGPUs =0
    requirements = []
    ile_gpu_cpus = 1   # CPUs to drive the ILE GPU job(s); >1 for multi-GPU fan-out
    if request_gpu:
        nGPUs=1
        if request_cross_platform:
            # recipe from https://opensciencegrid.atlassian.net/browse/HTCONDOR-2200
            nGPUs = 'countMatches(RequireGPUs, AvailableGPUs) >= 1 ? 1 : 0'
            ile_job.add_condor_cmd('rank', 'RequestGPUs')
        else:
            # Multi-GPU fan-out (RIFT_ILE_GPU_FANOUT): request the GPUs (+matching CPUs)
            # that ile_pre.sh then splits the intrinsic-grid range across.  req_g/req_c
            # are an int (fixed N) or a ClassAd expression ('auto-max-N' -> request up to
            # N of the GPUs available on the matched slot).  'auto'/'all' keep 1 here and
            # grab their GPUs at runtime from a node you have reserved.
            req_g, req_c = ile_gpu_request()
            if req_g != 1:
                nGPUs = req_g
                ile_gpu_cpus = req_c
                if not use_singularity:
                    ile_job.add_condor_cmd('request_CPUs', str(req_c))
        ile_job.add_condor_cmd('request_GPUs', str(nGPUs))
# Claim we don't need to make this request anymore to avoid out-of-memory errors. Also, no longer in 'requirements'
#        requirements.append("CUDAGlobalMemoryMb >= 2048")
    if use_singularity:
        # Compare to https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
        ile_job.add_condor_cmd('request_CPUs', str(ile_gpu_cpus))
        if singularity_runtime_select:
            # Runtime-select wrapper: the wrapper is the transferred executable
            # and it invokes apptainer itself, so do not ask HTCondor to enter
            # singularity or suppress executable transfer.
            pass
        else:
            ile_job.add_condor_cmd('transfer_executable', 'False')
        if singularity_container_universe:
            # Container universe: the per-machine image is delivered via
            # container_image, a $$()-substituted (match-time) literal -- emit it
            # raw/unquoted (a $$() value must not be wrapped in quotes), with NO
            # MY.SingularityImage / MY.SingularityBindCVMFS.  GPU access is
            # automatic under request_gpus; the executable runs inside the image.
            ile_job.add_condor_cmd("container_image", singularity_container_image_select)
        elif singularity_runtime_select:
            pass
        else:
            ile_job.add_condor_cmd("MY.SingularityBindCVMFS", 'True')
            if singularity_is_family:
                # Expression-valued: emit the ifThenElse raw, with NO surrounding
                # double quotes (a classad expression must not be quoted).
                ile_job.add_condor_cmd("MY.SingularityImage", singularity_image_expr)
            else:
                ile_job.add_condor_cmd("MY.SingularityImage", '"' + singularity_image_used + '"')
        ile_job.add_condor_cmd("MY.flock_local",'true')  # jobs can match to local pool !
        requirements.append("HAS_SINGULARITY=?=TRUE")
#               if not(use_simple_osg_requirements):
#                requirements.append("HAS_CVMFS_LIGO_CONTAINERS=?=TRUE")
            #ile_job.add_condor_cmd("requirements", ' (IS_GLIDEIN=?=True) && (HAS_LIGO_FRAMES=?=True) && (HAS_SINGULARITY=?=TRUE) && (HAS_CVMFS_LIGO_CONTAINERS=?=TRUE)')

    if use_oauth_files:
        # we are using some authentication to retrieve files from the file transfer list, for example, from distributed hosts, not just submit. eg urls provided
            ile_job.add_condor_cmd('use_oauth_services',use_oauth_files)
    if use_cvmfs_frames:
        requirements.append("HAS_LIGO_FRAMES=?=TRUE")
        if 'LIGO_OATH_SCOPE' in os.environ:
            ile_job.add_condor_cmd('use_oauth_services','igwn')
            ile_job.add_condor_cmd('igwn_oauth_permissions',os.environ['LIGO_OATH_SCOPE'])
        else:
            ile_job.add_condor_cmd('use_x509userproxy','True')
            if 'X509_USER_PROXY' in list(os.environ.keys()):
                print(" Storing copy of X509 user proxy -- beware expiration! ")
                cwd = os.getcwd()
                fname_proxy = cwd +"/my_proxy"  # this can get overwritten, that's fine - just renews, feature not bug
                os.system("cp ${X509_USER_PROXY} "  + fname_proxy)
            #            ile_job.add_condor_cmd('x509userproxy',os.environ['X509_USER_PROXY'])
                ile_job.add_condor_cmd('x509userproxy',fname_proxy)

    if use_osg:
#           if not(use_simple_osg_requirements):
#               requirements.append("IS_GLIDEIN=?=TRUE")
           # avoid black-holing jobs to specific machines that consistently fail. Uses history attribute for ad
           ile_job.add_condor_cmd('periodic_release','((HoldReasonCode == 45) && (HoldReasonSubCode == 0)) || (HoldReasonCode == 13)')
           ile_job.add_condor_cmd('job_machine_attrs','Machine')
           ile_job.add_condor_cmd('job_machine_attrs_history_length','4')
#           for indx in [1,2,3,4]:
#               requirements.append("TARGET.GLIDEIN_ResourceName=!=MY.MachineAttrGLIDEIN_ResourceName{}".format(indx))
           if "OSG_DESIRED_SITES" in os.environ:
               ile_job.add_condor_cmd('+DESIRED_SITES',os.environ["OSG_DESIRED_SITES"])
           if "OSG_UNDESIRED_SITES" in os.environ:
               ile_job.add_condor_cmd('+UNDESIRED_SITES',os.environ["OSG_UNDESIRED_SITES"])
           # Some options to automate restarts, acts on top of RETRY in dag
           if fragile_hold:
               ile_job.add_condor_cmd("periodic_release","(NumJobStarts < 5) && ((CurrentTime - EnteredCurrentStatus) > 600)")
               ile_job.add_condor_cmd("on_exit_hold","(ExitBySignal == True) || (ExitCode != 0)")
    if use_singularity or use_osg:
            # Set up file transfer options
           ile_job.add_condor_cmd("when_to_transfer_output",'ON_EXIT')

           # Stream log info
           if not ('RIFT_NOSTREAM_LOG' in os.environ):
               ile_job.add_condor_cmd("stream_error",'True')
               ile_job.add_condor_cmd("stream_output",'True')

    if use_osg and ( 'RIFT_BOOLEAN_LIST' in os.environ):
        extra_requirements = [ "{} =?= TRUE".format(x) for x in os.environ['RIFT_BOOLEAN_LIST'].split(',')]
        requirements += extra_requirements

    # Create prescript command to set up local.cache, only if frames are needed
    # if we have CVMFS frames, we should be copying local.cache over directly, with it already populated !
    if not(frames_local is None) and not(use_cvmfs_frames):   # should be required for singularity or osg
        try:
            lalapps_path2cache=os.environ['LALAPPS_PATH2CACHE']
        except KeyError:
            print("Variable LALAPPS_PATH2CACHE is unset, assume default lal_path2cache is appropriate")
            lalapps_path2cache="lal_path2cache"
        cmdname = 'ile_pre.sh'
        if transfer_files is None:
            transfer_files = []
        transfer_files += [frames_dir]
        # Test if we *need* ile_pre.sh : are path names already relative? DOES NOT WORK
        pre_needed = True
        if False: # try:
          with open('local.cache', 'r') as f:
            lines = f.readlines()
            fnames = [x.split()[-1] for x in lines]
            fnames_no_prefix = [x.replace('file:/','').replace('osdf:/','') for x in fnames]
            for name in fnames_no_prefix:
                if name[0] == '/':
                    pre_needed =True
        else: # except:
            print(" WARNING: local.cache file not present, reverting to ile_pre.sh ")
        if not(pre_needed):
            transfer_files += ['../local.cache']
        else:            
          transfer_files += ["../ile_pre.sh"]  # assuming default working directory setup
          with open(cmdname,'w') as f:
            f.write("#! /bin/bash -xe \n")
            f.write( "ls "+frames_local+" | {lalapps_path2cache} 1> local.cache \n".format(lalapps_path2cache=lalapps_path2cache))  # Danger: need user to correctly specify local.cache directory
            # Rewrite cache file to use relative paths, not a file:// operation
            f.write(" cat local.cache | awk '{print $1, $2, $3, $4}' > local_stripped.cache \n")
            f.write("for i in `ls " + frames_local + "`; do echo "+ frames_local + "/$i; done  > base_paths.dat \n")
            f.write("paste local_stripped.cache base_paths.dat > local_relative.cache \n")
            f.write("cp local_relative.cache local.cache \n")
            # Only GPU ILE jobs fan out; a CPU-only ILE job bakes '1' so the default
            # 'all' policy never makes a non-GPU job grab the node's GPUs.
            f.write(ile_invocation_shell(exe, fanout=(ile_gpu_fanout_value() if request_gpu else '1'), exe_from_arg=ile_profiles_defined))
            os.system("chmod a+x ile_pre.sh")
            ile_job.set_executable("ile_pre.sh")  # transferred, used as executable
            singularity_inner_exe = "./ile_pre.sh"
#          ile_job.add_condor_cmd('+PreCmd', '"ile_pre.sh"')
    elif ile_profiles_active:
        # No frame prescript, but the executable still has to come from the
        # --rift-ile-exe argument: run ILE through a minimal transferred dispatcher.
        # Single GPU, as when the executable runs directly.
        cmdname = 'ile_dispatch.sh'
        if transfer_files is None:
            transfer_files = []
        elif not isinstance(transfer_files, list):
            transfer_files = [transfer_files]
        transfer_files += ["../" + cmdname]
        with open(cmdname, 'w') as f:
            f.write("#! /bin/bash -e \n")
            f.write(ile_invocation_shell(exe, fanout='1', exe_from_arg=True))
        os.system("chmod a+x " + cmdname)
        ile_job.set_executable(cmdname)
        singularity_inner_exe = "./" + cmdname

    if ile_profiles_active:
        # One selector per choice, all over the same branches, so the image, the
        # executable and the memory always come from the same manifest entry.  The
        # schedd records the chosen values per match (MATCH_EXP_*, MemoryProvisioned).
        ile_job.add_condor_cmd('MY.RIFTILEProfile', build_profile_label_expr(_manifest))
        ile_job.add_condor_cmd('MY.RIFTILEProfileMatched', '"$$([MY.RIFTILEProfile])"')
        ile_job.add_condor_cmd('MY.RIFTILEExe', build_ile_exe_expr(_manifest, exe, singularity_base_exe_path))
        # An argument, not the environment: getenv, resolved-env statements and
        # later environment commands cannot drop or mangle it.  ile_pre.sh is shared
        # by every ILE-family job; one without this argument runs the default.
        ile_job.add_arg(ILE_EXE_ARG + '$$([MY.RIFTILEExe])')


#    if use_osg:
#        ile_job.add_condor_cmd("MY.OpenScienceGrid",'True')
#    if use_cvmfs_frames:
#        transfer_files += ["../local.cache"]
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    # Avoid undesirable hosts in RIFT_AVOID_HOSTS
    if 'RIFT_AVOID_HOSTS' in os.environ:
        line = os.environ['RIFT_AVOID_HOSTS']
        line = line.rstrip()
        if line:
            name_list = line.split(',')
            for name in name_list:
                requirements.append('TARGET.Machine =!= "{}" '.format(name))

    # Container-family GPU jobs: exclude slots that don't advertise the machine-level
    # capability attribute the per-machine image selection reads.  ~45% of CIT GPU
    # slots satisfy the per-GPU require_gpus floor but don't advertise the rollup
    # attr, so the $$()/ifThenElse "cannot expand" and the job HOLDS.  Excluding
    # them is safe; guessing an image is not (an undefined slot could be a Blackwell
    # that hard-fails on the older fallback).  Only when a GPU is actually requested.
    if singularity_is_family and request_gpu:
        requirements.append(build_capability_defined_requirement(_manifest))

    # Write requirements
    # From https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    if not transfer_files is None:
        if not isinstance(transfer_files, list):
            fname_str = ','.join(part for part in [transfer_files] + extra_files if part)
        else:
            fname_str = ','.join(transfer_files+extra_files)
        fname_str=fname_str.strip()
        ile_job.add_condor_cmd('transfer_input_files', fname_str)
        ile_job.add_condor_cmd('should_transfer_files','YES')
        if singularity_container_universe and request_gpu:
            # condor_submit APPENDS the container_image value to the derived
            # TransferInput.  Our selector names basenames (it may not contain a
            # '/'), so that appended entry would ask the execute point to fetch a
            # bare file name from the access point and fail.  Set TransferInput
            # directly -- emitted after transfer_input_files, it wins -- so the
            # list is exactly ours, with the matched image supplied by the
            # comma-free $$() ternary already in extra_files.
            ile_job.add_condor_cmd('MY.TransferInput', '"' + fname_str.replace('"', '\\"') + '"')

    if not transfer_output_files is None:
        if not isinstance(transfer_output_files, list):
            fname_str=transfer_output_files
        else:
            fname_str = ','.join(transfer_output_files)
        fname_str=fname_str.strip()
        ile_job.add_condor_cmd('transfer_output_files', fname_str)
 
    # Periodic remove: kill jobs running longer than max runtime
    # https://stackoverflow.com/questions/5900400/maximum-run-time-in-condor
    if not(max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60*max_runtime_minutes)
        ile_job.add_condor_cmd('periodic_remove', remove_str)

    # require_gpus: compose the user's RIFT_REQUIRE_GPUS (used today to block
    # incompatible hosts by DeviceName) with the container family's capability
    # floor (lowest capability any image in the family supports).  Both apply;
    # neither is silently dropped.  (new convention 'require_gpus = ' specifies
    # conditions on GPU properties)
    require_gpus_terms = []
    if 'RIFT_REQUIRE_GPUS' in os.environ:
        require_gpus_terms.append('({})'.format(os.environ['RIFT_REQUIRE_GPUS']))
    if singularity_is_family and singularity_require_gpus_floor:
        require_gpus_terms.append('({})'.format(singularity_require_gpus_floor))
    if require_gpus_terms:
        ile_job.add_condor_cmd('require_gpus', ' && '.join(require_gpus_terms))
    

    ###
    ### SUGGESTION FROM STUART (for later)
    # request_memory = ifthenelse( (LastHoldReasonCode=!=34 && LastHoldReasonCode=!=26), InitialRequestMemory, int(1.5 * NumJobStarts * MemoryUsage) )
    # periodic_release = ((HoldReasonCode =?= 34) || (HoldReasonCode =?= 26))
    # This will automatically release a job that is put on hold for using too much memory with a 50% increased memory request each tim.e
    if condor_commands is not None:
        for cmd, value in condor_commands.items():
            ile_job.add_condor_cmd(cmd, value)

    if singularity_runtime_select:
        wrapper_text = build_runtime_selection_wrapper(_manifest, inner_command=singularity_inner_exe)
        wrapper_name = 'rift_container_select.sh'
        with open(wrapper_name, 'w') as f:
            f.write(wrapper_text)
        os.system('chmod a+x ' + wrapper_name)
        ile_job.set_executable(wrapper_name)

    return ile_job, ile_sub_name



def write_consolidate_sub_simple(tag='consolidate', exe=None, base=None,target=None,universe="vanilla",arg_str=None,log_dir=None, use_eos=False,ncopies=1,no_grid=False, max_runtime_minutes=120,extra_text='',**kwargs):
    """
    Write a submit file for launching a consolidation job
       util_ILEdagPostprocess.sh   # suitable for ILE consolidation.  
       arg_str   # add argument (used for NR postprocessing, to identify group)


    """

    exe = exe or which("util_ILEdagPostprocess.sh")

    # Create executable if needed  (using extra_text as flag for now)
    # Note 'base' refers to the working diretory here, so we need to back up
    base_str = ''
    if len(extra_text) > 0:
        if not (base is None):
            base_0 = base[0]
            remove_last_path = '/'.join(base.split('/')[:-1])
            base_str = ' ' + remove_last_path +"/"

        cmdname = "con_sub.sh"
        
        with open(cmdname,'w') as f:        
            f.write("#! /usr/bin/env bash\n")
            f.write(extra_text+"\n")
            extra_args = ''
            f.write( exe +  " $@  \n")

        st = os.stat(cmdname)
        import stat
        os.chmod(cmdname, st.st_mode | stat.S_IEXEC)

        exe = base_str + "con_sub.sh"

    
    ile_job = CondorDAGJob(universe=universe, executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")


    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    # Add manual options for input, output
    ile_job.add_arg(base) # what directory to load
    ile_job.add_arg(target) # where to put the output (label), in CWD
    ile_job.add_arg(arg_str)
    #
    # NO OPTIONS
    #
#    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
#    arg_str = arg_str.lstrip('-')
#    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#    ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line


    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))



    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")
        
    

    ###
    ### SUGGESTION FROM STUART (for later)
    # request_memory = ifthenelse( (LastHoldReasonCode=!=34 && LastHoldReasonCode=!=26), InitialRequestMemory, int(1.5 * NumJobStarts * MemoryUsage) )
    # periodic_release = ((HoldReasonCode =?= 34) || (HoldReasonCode =?= 26))
    # This will automatically release a job that is put on hold for using too much memory with a 50% increased memory request each tim.e

    # Periodic remove: kill jobs running longer than max runtime
    # https://stackoverflow.com/questions/5900400/maximum-run-time-in-condor
    if not(max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60*max_runtime_minutes)
        ile_job.add_condor_cmd('periodic_remove', remove_str)


    return ile_job, ile_sub_name



def write_calpilot_sub(tag='calpilot', exe=None, log_dir=None, universe="vanilla",
                       working_directory=None, ile_args_file=None, top_fraction=0.05,
                       max_points=32, request_memory=4096, request_gpu=True,
                       singularity_image=None, max_runtime_minutes=300,
                       use_osg=False, use_singularity=False, frames_dir=None,
                       use_oauth_files=False, transfer_files=None, **kwargs):
    """Submit file for a calibration PILOT stage (Option C; see
    RIFT/calmarg/DESIGN_adaptive_driver.md): harvest top-lnL points from iteration
    $(macroiteration)'s composite, run ILE --calibration-dump-responsibilities on them,
    fit + consolidate a cal proposal that seeds wide_{N+1}.  Runs util_CalPilotStage.py.

    Macros expected at instantiation: macroiteration, macroiterationprev.
    Produces  <wd>/cal_consolidated_$(macroiteration).npz  (consumed by wide_{N+1} ILE via
    --calibration-proposal-breadcrumb).

    OSG/container (use_osg/use_singularity): the CALPILOT job runs ILE internally, so it
    needs the SAME input set as a wide ILE job -- mirrors write_ILE_sub_simple:
      - runs in the singularity image (exe at SINGULARITY_BASE_EXE_DIR);
      - a prescript (calpilot_pre.sh) rebuilds local.cache from the transferred frames;
      - transfer_input_files = transfer_files (PSD + cal envelopes) + frames_dir + the
        composite + args_ile.txt; transfer_output_files = the consolidated breadcrumb;
      - the stage args reference BASENAMES (the worker has no shared filesystem).
    Refinement (--prev-breadcrumb) is skipped on OSG: the previous breadcrumb is produced
    at runtime so it cannot be reliably listed for transfer (esp. iteration 0); each OSG
    pilot is an independent cold start (safe -- the fit shrinks toward the prior).
    NOTE: untested off-CIT; validate the container + transfer on a real OSG run.
    """
    exe = exe or which("util_CalPilotStage.py")
    wd = working_directory
    on_osg = bool(use_osg or use_singularity)
    exe_base = os.path.basename(exe)
    frames_local = os.path.basename(frames_dir) if frames_dir else None
    if transfer_files is None:
        transfer_files = []
    transfer_files = list(transfer_files)

    # Container family manifest support -- mirror write_ILE_sub_simple.  The CALPILOT
    # job runs ILE internally (GPU path), so a .yaml/.yml manifest must be expanded
    # to a per-machine image exactly like a wide ILE job; otherwise the raw manifest
    # path is handed to condor as the image and the job fails.  Two modes:
    #   * legacy (default): execute-side MY.SingularityImage = ifThenElse(...) -- works
    #     on the CIT-local pool but OSPool pilots read it as a literal string and hold.
    #   * container universe (opt-in via RIFT_CONTAINER_UNIVERSE): universe=container +
    #     container_image = $$([...]), a match-time machine-ad substitution the schedd
    #     resolves to a literal image before the job reaches the EP -- OSG-safe.
    # A plain .sif / osdf:// value keeps the legacy single-image behavior below.
    singularity_is_family = False
    singularity_container_universe = False
    singularity_container_image_select = None
    singularity_image_expr = None
    singularity_require_gpus_floor = None
    if singularity_image and is_container_manifest(singularity_image):
        singularity_is_family = True
        _manifest = load_container_manifest(singularity_image)
        if request_gpu:
            singularity_image_expr = build_singularity_image_expr(_manifest)
            singularity_require_gpus_floor = build_require_gpus_floor(_manifest)
            transfer_image = build_transfer_input_expr(_manifest)
        else:
            cpu_runtime, transfer_image = build_fallback_single_image(_manifest)
            singularity_image_expr = f'"{cpu_runtime}"'
        singularity_container_universe = bool(use_singularity and os.environ.get('RIFT_CONTAINER_UNIVERSE'))
        if singularity_container_universe:
            singularity_container_image_select = build_container_image_select(_manifest, request_gpu=request_gpu)
        # Selective ($$()) transfer of only the matched osdf image (comma-free so it
        # survives transfer_input_files comma-splitting).  Container universe needs it
        # too: its container_image selector names BASENAMES (it may not contain a '/',
        # or condor_submit truncates it), so the image arrives by file transfer.
        # (container universe requires use_singularity, which already implies on_osg)
        if on_osg and transfer_image and (request_gpu or not singularity_container_universe):
            transfer_files += [transfer_image]

    if use_singularity:
        base = os.environ.get('SINGULARITY_BASE_EXE_DIR', '/usr/bin/')
        exe = base.rstrip('/') + '/' + exe_base

    # On OSG/container there is no shared FS: the stage's inputs are transferred FLAT into
    # the job scratch dir, so reference them by basename and run in '.'; on a local shared
    # FS use absolute paths.
    if on_osg:
        composite_arg = "consolidated_$(macroiteration).composite"
        ile_args_arg  = os.path.basename(ile_args_file) if ile_args_file else "args_ile.txt"
        out_arg       = "cal_consolidated_$(macroiteration).npz"
        workdir_arg   = "."
    else:
        composite_arg = wd + "/consolidated_$(macroiteration).composite"
        ile_args_arg  = ile_args_file
        out_arg       = wd + "/cal_consolidated_$(macroiteration).npz"
        workdir_arg   = wd

    # Prescript: on OSG, rebuild local.cache (relative paths) from the transferred frames,
    # then exec the stage.  Mirrors write_ILE_sub_simple's ile_pre.sh.
    if on_osg and frames_local:
        lalapps_path2cache = os.environ.get('LALAPPS_PATH2CACHE', 'lal_path2cache')
        pre = 'calpilot_pre.sh'
        with open(pre, 'w') as f:
            f.write("#! /bin/bash -xe \n")
            f.write("ls {0} | {1} 1> local.cache \n".format(frames_local, lalapps_path2cache))
            f.write("cat local.cache | awk '{print $1, $2, $3, $4}' > local_stripped.cache \n")
            f.write("for i in `ls {0}`; do echo {0}/$i; done > base_paths.dat \n".format(frames_local))
            f.write("paste local_stripped.cache base_paths.dat > local_relative.cache \n")
            f.write("cp local_relative.cache local.cache \n")
            f.write('{0} "$@" \n'.format(exe))
        os.system("chmod a+x " + pre)
        transfer_files += [os.path.abspath(pre), frames_dir]
        exe = pre

    # Container universe (opt-in) runs the executable inside container_image directly;
    # otherwise stay vanilla + (optional) condor singularity.
    job = pipeline.CondorDAGJob(universe=("container" if singularity_container_universe else "vanilla"), executable=exe)
    sub_name = tag + '.sub'
    job.set_sub_file(sub_name)

    # arguments (per-iteration files via condor macros)
    job.add_opt("composite", composite_arg)
    job.add_opt("ile-args-file", ile_args_arg)
    job.add_opt("iteration", "$(macroiteration)")
    job.add_opt("output-breadcrumb", out_arg)
    if not on_osg:
        job.add_opt("prev-breadcrumb", wd + "/cal_consolidated_$(macroiterationprev).npz")
    job.add_opt("top-fraction", str(top_fraction))
    job.add_opt("max-points", str(max_points))
    job.add_opt("workdir", workdir_arg)

    uniq_str = "$(macroiteration)-$(cluster)-$(process)"
    job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if default_resolved_env:
        job.add_condor_cmd('environment', default_resolved_env)
    else:
        job.add_condor_cmd('getenv', default_getenv_value)
    job.add_condor_cmd('request_memory', str(request_memory) + "M")
    if request_gpu:
        job.add_condor_cmd('request_GPUs', '1')          # the pilot runs ILE (GPU path)

    requirements = []
    if use_singularity and singularity_image:
        job.add_condor_cmd('transfer_executable', 'False')
        if singularity_container_universe:
            # Container universe: the per-machine image is delivered via container_image,
            # a $$()-substituted (match-time) literal -- emit it raw/unquoted (a $$()
            # value must not be wrapped in quotes), with NO MY.SingularityImage /
            # MY.SingularityBindCVMFS.  GPU access is automatic under request_gpus.
            job.add_condor_cmd("container_image", singularity_container_image_select)
        else:
            job.add_condor_cmd("MY.SingularityBindCVMFS", 'True')
            if singularity_is_family:
                # Expression-valued: emit the ifThenElse raw, with NO surrounding double
                # quotes (a classad expression must not be quoted).
                job.add_condor_cmd("MY.SingularityImage", singularity_image_expr)
            else:
                job.add_condor_cmd("MY.SingularityImage", '"' + singularity_image + '"')
        job.add_condor_cmd("MY.flock_local", 'true')
        requirements.append("HAS_SINGULARITY=?=TRUE")
    elif singularity_image:
        job.add_condor_cmd("+SingularityImage", '"' + singularity_image + '"')

    # require_gpus: compose the user's RIFT_REQUIRE_GPUS with the container family's
    # capability floor (mirrors write_ILE_sub_simple) so a manifest job never matches a
    # GPU less capable than anything we ship.  CALPILOT requests a GPU (runs ILE).
    if request_gpu:
        require_gpus_terms = []
        if 'RIFT_REQUIRE_GPUS' in os.environ:
            require_gpus_terms.append('({})'.format(os.environ['RIFT_REQUIRE_GPUS']))
        if singularity_is_family and singularity_require_gpus_floor:
            require_gpus_terms.append('({})'.format(singularity_require_gpus_floor))
        if require_gpus_terms:
            job.add_condor_cmd('require_gpus', ' && '.join(require_gpus_terms))
    if use_oauth_files:
        job.add_condor_cmd('use_oauth_services', use_oauth_files)

    if on_osg:
        # absolute paths -> condor transfers each to the worker scratch dir by basename,
        # which is what the stage args (basenames) reference.
        transfer_files += [wd + "/consolidated_$(macroiteration).composite", ile_args_file]
        _tif_str = ','.join(transfer_files)
        job.add_condor_cmd('transfer_input_files', _tif_str)
        job.add_condor_cmd('should_transfer_files', 'YES')
        if singularity_container_universe and request_gpu:
            # condor_submit APPENDS the container_image value to the derived
            # TransferInput; our selector names basenames, so that entry would ask
            # the execute point to fetch a bare file name and fail.  Pin the list.
            job.add_condor_cmd('MY.TransferInput', '"' + _tif_str.replace('"', '\\"') + '"')
        job.add_condor_cmd('when_to_transfer_output', 'ON_EXIT')
        job.add_condor_cmd('transfer_output_files', 'cal_consolidated_$(macroiteration).npz')
    # Container-family GPU jobs (CALPILOT runs ILE on a GPU): exclude slots that
    # don't advertise the capability attr the per-machine image selection reads,
    # else the $$()/ifThenElse "cannot expand" and the job HOLDS (see ILE).
    if singularity_is_family and request_gpu:
        requirements.append(build_capability_defined_requirement(_manifest))

    if requirements:
        requirements += _nonworker_extra_requirements()
        job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        job.add_condor_cmd('accounting_group', os.environ['LIGO_ACCOUNTING'])
        job.add_condor_cmd('accounting_group_user', os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  Add manually to %s !" % sub_name)
    if not (max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60 * max_runtime_minutes)
        job.add_condor_cmd('periodic_remove', remove_str)
    return job, sub_name


def write_extrconsolidate_sub(tag='extrconsolidate', exe=None, log_dir=None, universe="local",
                              working_directory=None, request_memory=2048, select="lnL",
                              max_runtime_minutes=30, **kwargs):
    """Submit file for the EXTRINSIC handoff consolidation stage (see
    RIFT/calmarg/DESIGN_extrinsic_handoff.md).  Runs util_ExtrinsicConsolidate.py.

    After iteration $(macroiteration)'s wide ILE jobs each drop a per-event extrinsic
    proposal breadcrumb (extr_proposal_$(macroiteration)_<event>.npz, written by ILE
    --extrinsic-proposal-output), this job picks the single most representative one and
    writes  <wd>/extr_consolidated_$(macroiteration).npz , which SEEDS the wide ILE jobs of
    iteration $(macroiteration)+1 via --extrinsic-proposal-breadcrumb.

    Runs in the LOCAL universe on the submit node: it is pure-python file selection (no GPU,
    no ILE, no container, no frames).  On OSG the per-event ILE outputs are transferred back
    to <wd>/iteration_<it>_ile on the submit node (ILE's transfer_output_files default), so a
    local-universe job reads them directly from the shared FS -- no per-event input transfer
    (which condor cannot glob anyway).  The output breadcrumb is ALWAYS written (empty if no
    valid input), so the next iteration's seed/transfer never fails.

    Macros expected at instantiation: macroiteration.
    """
    exe = exe or which("util_ExtrinsicConsolidate.py")
    wd = working_directory
    job = pipeline.CondorDAGJob(universe=universe, executable=exe)
    sub_name = tag + '.sub'
    job.set_sub_file(sub_name)

    # per-event proposals land in the ILE initialdir; pick best -> consolidated breadcrumb in
    # wd (where wide_{N+1} ILE's --extrinsic-proposal-breadcrumb path points).
    job.add_opt("input-glob", wd + "/iteration_$(macroiteration)_ile/extr_proposal_$(macroiteration)_*.npz")
    job.add_opt("output", wd + "/extr_consolidated_$(macroiteration).npz")
    job.add_opt("iteration", "$(macroiteration)")
    job.add_opt("select", select)

    uniq_str = "$(macroiteration)-$(cluster)-$(process)"
    job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if default_resolved_env:
        job.add_condor_cmd('environment', default_resolved_env)
    else:
        job.add_condor_cmd('getenv', default_getenv_value)
    job.add_condor_cmd('request_memory', str(request_memory) + "M")

    try:
        job.add_condor_cmd('accounting_group', os.environ['LIGO_ACCOUNTING'])
        job.add_condor_cmd('accounting_group_user', os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  Add manually to %s !" % sub_name)
    if not (max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60 * max_runtime_minutes)
        job.add_condor_cmd('periodic_remove', remove_str)
    return job, sub_name


def write_unify_sub_simple(tag='unify', exe=None, base=None,target=None,universe="vanilla",arg_str=None,log_dir=None, use_eos=False,ncopies=1,no_grid=False, max_runtime_minutes=60,extra_text='',script_name=None,glob_pattern='*.composite',fail_on_error=False,**kwargs):
    """
    Write a submit file for launching a consolidation job
       util_ILEdagPostprocess.sh   # suitable for ILE consolidation.  
       arg_str   # add argument (used for NR postprocessing, to identify group)


    """

    if exe is None:
        if str(os.environ.get("RIFT_HYPERPIPELINE_FORMAT", "")).strip().lower() in ("1", "true", "yes", "on"):
            exe = which("util_CleanILE_hyperpipeline.py")
            if not exe:
                exe = os.path.abspath(os.path.join(
                    os.path.dirname(__file__), "..", "..", "bin",
                    "util_CleanILE_hyperpipeline.py"))
        else:
            exe = which("util_CleanILE.py")  # like cat, but properly accounts for *independent* duplicates. (Danger if identical). Also strips large errors

    # Write unify.sh
    #    - problem of globbing inside condor commands
    #    - problem that *.composite files from intermediate results will generally NOT be present 
    # script_name: a workflow with more than one unify job (e.g. a pooled
    # cross-model net AND a per-model net) needs a distinct script per job,
    # or the second write clobbers the first.
    cmdname = script_name if script_name else 'unify.sh'
    base_str = ''
    if not (base is None):
        base_str = ' ' + base +"/"
    # A condor macro CANNOT be interpolated into this shell script: inside bash,
    # $(macroapprox) is COMMAND SUBSTITUTION, so it runs a nonexistent command,
    # expands to the empty string, and the glob silently matches nothing.  When
    # the pattern carries a macro, pass it as an ARGUMENT ($1) and let condor
    # expand it in the submit file -- which is how join_grids.sh already works.
    pattern_is_macro = "$(" in glob_pattern
    glob_str = base_str + ("$1" if pattern_is_macro else glob_pattern)
    with open(cmdname,'w') as f:        
        f.write("#! /usr/bin/env bash\n")
        if len(extra_text) > 0:
            f.write(extra_text+"\n")
        f.write( "ls " + glob_str+"  1>&2 \n")  # write filenames being concatenated to stderr
        # Sometimes we need to pass --eccentricity or --tabular-eos-file etc to util_CleanILE.py
        extra_args = ''
        if arg_str:
            extra_args = arg_str
        f.write( exe + extra_args+ glob_str+ " \n")
        # Historical single-model workflows fall back to raw concatenation if
        # CleanILE fails.  A model-aware workflow must fail closed: otherwise
        # a validation error silently changes model marginalization into flat
        # replica pooling while the DAG reports success.
        f.write("""ret_value=$?
if [ $ret_value -eq 0 ]; then
  exit 0
""")
        if fail_on_error:
            f.write("else\n  exit $ret_value\n")
        else:
            f.write("""else
  cat {}
""".format(glob_str))
        f.write("fi\n")
    st = os.stat(cmdname)
    import stat
    os.chmod(cmdname, st.st_mode | stat.S_IEXEC)


    ile_job = CondorDAGJob(universe=universe, executable=base_str+cmdname) # force full prefix
    if pattern_is_macro:
        ile_job.add_arg(glob_pattern)   # condor expands the macro here, not bash
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    # Add manual options for input, output
#    ile_job.add_arg('*.composite') # what to do

    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file(target)

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    # Periodic remove: kill jobs running longer than max runtime
    # https://stackoverflow.com/questions/5900400/maximum-run-time-in-condor
    if not(max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60*max_runtime_minutes)
        ile_job.add_condor_cmd('periodic_remove', remove_str)

    return ile_job, ile_sub_name

def write_convert_sub(tag='convert', exe=None, file_input=None,file_output=None,universe="vanilla",arg_str='',log_dir=None, use_eos=False,ncopies=1, no_grid=False,max_runtime_minutes=120,**kwargs):
    """
    Write a submit file for launching a 'convert' job
       convert_output_format_ile2inference

    """

    exe = exe or which("convert_output_format_ile2inference")  # like cat, but properly accounts for *independent* duplicates. (Danger if identical). Also strips large errors

    ile_job = CondorDAGJob(universe=universe, executable=exe)
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    if not(arg_str is None or len(arg_str)<2):
        arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
        arg_str = arg_str.lstrip('-')
        ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#        ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
    if file_input is not None:
        # a tool whose inputs are all named options has no trailing positional;
        # adding one unguarded appends the literal string "None" to the command
        ile_job.add_arg(file_input)
    
    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file(file_output)

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    # no grid
    if no_grid:  # very aggressively enforce staying on the current filesystem!
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"none"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True

    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))
        
    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    # Periodic remove: kill jobs running longer than max runtime
    # https://stackoverflow.com/questions/5900400/maximum-run-time-in-condor
    if not(max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60*max_runtime_minutes)
        ile_job.add_condor_cmd('periodic_remove', remove_str)

    return ile_job, ile_sub_name


def write_test_sub(tag='converge', exe=None,samples_files=None, base=None,target=None,universe="target",arg_str=None,log_dir=None, use_eos=False,ncopies=1, no_grid=False,**kwargs):
    """
    Write a submit file for launching a convergence test job

    """

    exe = exe or which("convergence_test_samples.py") 

    ile_job = CondorDAGJob(universe=universe, executable=exe)
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#    ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line

    # Add options for two parameter files
    for name in samples_files:
#        ile_job.add_opt("samples",name)  # do not add in usual fashion, because otherwise the key's value is overwritten
        ile_job.add_opt("samples " + name,'')  

    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file(target)

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True


    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name

def write_refine_sub(tag='refine', exe=None, input_net=None,input_grid=None,output=None,universe="vanilla",out_dir=None,log_dir=None, use_eos=False,ncopies=1,arg_str=None,request_memory=1024,arg_vals=None, target=None,no_grid=False,**kwargs):
    """
    Write a submit file for creating a refined CIP grid for NR-based runs.
    """
    
    exe = exe or which("util_TestSpokesIO.py")

    ile_job = CondorDAGJob(universe="vanilla", executable=exe)

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs                                                                                                                     
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
    #    ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line                                                    

    ile_job.add_opt("fname-dat", input_net)
    ile_job.add_opt("fname", input_grid)
    ile_job.add_opt("save-refinement-fname", output)

    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option                                                                                                                   
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file(target)

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example:
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all
    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to refine.sub !")

    return ile_job, ile_sub_name

def write_plot_sub(tag='converge', exe=None,samples_files=None, base=None,target=None,arg_str=None,log_dir=None, use_eos=False,ncopies=1, **kwargs):
    """
    Write a submit file for launching a final plot.  Note the user can in principle specify several samples (e.g., several iterations, if we want to diagnose them)

    """

    exe = exe or which("plot_posterior_corner.py") 

    ile_job = CondorDAGJob(universe="vanilla", executable=exe)

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#    ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line

    # Add options for two parameter files
    for name in samples_files:
#        ile_job.add_opt("samples",name)  # do not add in usual fashion, because otherwise the key's value is overwritten
        ile_job.add_opt("posterior-file " + name,'')  

    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file(target)

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name




def write_init_sub(tag='gridinit', exe=None,arg_str=None,log_dir=None, use_eos=False,ncopies=1, **kwargs):
    """
    Write a submit file for launching a grid initialization job.
    Note this routine MUST create whatever files are needed by the ILE iteration

    """

    exe = exe or which("util_ManualOverlapGrid.py") 

    ile_job = CondorDAGJob(universe="vanilla", executable=exe)

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#    ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line

    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 


    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name



def write_seed_climb_sub(tag='seed_climb', exe=None, arg_str='', log_dir=None, out_dir=None,
                         request_memory=8192, request_gpus=0, request_disk='4G',
                         use_singularity=False, singularity_image=None,
                         universe='vanilla', condor_commands=None, **kwargs):
    """
    Submit file for the transverse-spin seed climb (util_TransverseSeedClimb.py).

    Run the climber with explicit arg_str arguments in out_dir.  The caller
    chooses prepend, parallel or composite inputs and outputs, and places the
    node using DAG dependencies.  Inputs and outputs need a filesystem shared
    with the worker: this helper does not stage input files.  request_gpus
    reserves a device; the runtime arguments and backend determine its use.
    """
    exe = exe or which("util_TransverseSeedClimb.py")
    job = CondorDAGJob(universe=universe, executable=exe)
    sub_name = tag + '.sub'
    job.set_sub_file(sub_name)
    job.add_opt(arg_str.strip().lstrip('-'), '')   # add_opt prepends '--'
    log_dir = log_dir or ((out_dir + "/") if out_dir else "")
    uniq_str = "$(cluster)-$(process)"
    job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))
    if out_dir:
        job.add_condor_cmd('initialdir', out_dir)
    env = "OMP_NUM_THREADS=1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false"
    if use_singularity and singularity_image:
        # getenv=* would carry the submit host's HOME, which the container
        # runtime then fails to create on the worker.  Pass RIFT variables only,
        # plus an explicit checkout for a climber not yet in the image.
        job.add_condor_cmd('getenv', os.environ.get('RIFT_GETENV_OSG', '*RIFT*'))
        if os.environ.get('RIFT_SEED_CLIMB_PYTHONPATH'):
            env += " PYTHONPATH=" + os.environ['RIFT_SEED_CLIMB_PYTHONPATH']
    else:
        job.add_condor_cmd('getenv', default_getenv_value)
    job.add_condor_cmd('request_memory', str(request_memory) + "M")
    job.add_condor_cmd('request_disk', request_disk)
    job.add_condor_cmd('environment', '"' + env + '"')
    if request_gpus:
        job.add_condor_cmd('request_GPUs', str(int(request_gpus)))
    climb_requirements = None
    if use_singularity and singularity_image:
        # The climb reads and writes the run directory in place, so it must stay
        # in the CIT pool, where /scratch is mounted; the executable is a path
        # inside the container (or on a filesystem the container binds).
        job.add_condor_cmd('MY.SingularityImage', '"' + singularity_image + '"')
        job.add_condor_cmd('MY.SingularityBindCVMFS', 'True')
        # No flock_local: the CIT schedd rewrites it to POOLS = "IGWN,CIT".
        job.add_condor_cmd('MY.POOLS', '"CIT"')
        # prebuilt jaxlib needs AVX; CIT's x86_64-v1 GPU hosts (GTX 1050 Ti) lack it
        climb_requirements = '(HAS_SINGULARITY=?=TRUE) && (TARGET.Microarch =!= "x86_64-v1") && (TARGET.has_avx =!= False)'
        job.add_condor_cmd('transfer_executable', 'False')
        # A transfer sandbox gives the container a HOME; without one, Singularity
        # tries to create the submit user's /home on the worker and fails.
        job.add_condor_cmd('should_transfer_files', 'YES')
        job.add_condor_cmd('when_to_transfer_output', 'ON_EXIT')
        # stream logs: an evicted sandboxed job otherwise returns no output at all
        job.add_condor_cmd('stream_output', 'True')
        job.add_condor_cmd('stream_error', 'True')
    if condor_commands is not None:
        for cmd, value in condor_commands.items():
            if climb_requirements is not None and cmd.lower() == 'requirements':
                # Condor submit keys are case insensitive. Keep container and
                # CPU eligibility when inheriting ILE GPU requirements.
                climb_requirements += ' && (' + str(value).strip() + ')'   # ILE command values keep their newline
                continue
            job.add_condor_cmd(cmd, value)
    if climb_requirements is not None:
        job.add_condor_cmd('requirements', climb_requirements)
    try:
        job.add_condor_cmd('accounting_group', os.environ['LIGO_ACCOUNTING'])
        job.add_condor_cmd('accounting_group_user', os.environ['LIGO_USER_NAME'])
    except KeyError:
        print(" LIGO accounting information not available.  You must add this manually to " + sub_name)
    return job, sub_name


def write_psd_sub_BW_monoblock(tag='PSD_BW_mono', exe=None, log_dir=None, ncopies=1,arg_str=None,request_memory=4096,arg_vals=None, transfer_files=None,transfer_output_files=None,use_singularity=False,use_osg=False,singularity_image=None,frames_dir=None,cache_file=None,psd_length=4,srate=4096,data_start_time=None,event_time=None,universe='local',no_grid=False,**kwargs):
    """
    Write a submit file for constructing the PSD using BW
    Modern argument syntax for BW
    Note that *all ifo-specific results must be set outside this loop*, to work sensibly, and passed as an argument

    Inputs:
      - channel_dict['H1']  = [channel_name, flow_ifo]
    Outputs:
        - An instance of the CondorDAGJob that was generated for BW
    """
    exe = exe or which("BayesWave")
    if exe is None:
        print(" BayesWave not available, hard fail ")
        sys.exit(0)
    frames_local = None

    ile_job = CondorDAGJob(universe=universe, executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')



    requirements =[]
    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))


    #
    # Loop over IFOs
    # You should only have one, in the workflow for which this is intended
    # Problem: 
    ile_job.add_arg("$(macroargument0)")


    #
    # Add mandatory options
    ile_job.add_opt('Niter', '1000100')
    ile_job.add_opt('Nchain', '20')
    ile_job.add_opt('Dmax', '200')  # limit number of dimensions in model
    ile_job.add_opt('resume', '')
    ile_job.add_opt('progress', '')
    ile_job.add_opt('checkpoint', '')
    ile_job.add_opt('bayesLine', '')
    ile_job.add_opt('cleanOnly', '')
    ile_job.add_opt('updateGeocenterPSD', '')
    ile_job.add_opt('dataseed', '1234')  # make reproducible

    ile_job.add_opt('trigtime', str(event_time))
    ile_job.add_opt('psdstart', str(event_time-(psd_length-2)))
    ile_job.add_opt('segment-start', str(event_time-(psd_length-2)))
    ile_job.add_opt('seglen', str(psd_length))
    ile_job.add_opt('psdlength', str(psd_length))
    ile_job.add_opt('srate', str(srate))
    ile_job.add_opt('outputDir', 'output_$(ifo)')





    # Add lame initial argument
    if "output_file" in kwargs and kwargs["output_file"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["output_file"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
        del kwargs["output_file"]
        if "save_samples" in kwargs and kwargs["save_samples"] is True:
            ile_job.add_opt("save-samples", None)
            del kwargs["save_samples"]


    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 

    # Write requirements
    # From https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name


def write_psd_sub_BW_step1(tag='PSD_BW_post', exe=None, log_dir=None, ncopies=1,arg_str=None,request_memory=4096,arg_vals=None, transfer_files=None,transfer_output_files=None,use_singularity=False,use_osg=False,singularity_image=None,frames_dir=None,cache_file=None,channel_dict=None,psd_length=4,srate=4096,data_start_time=None,event_time=None,**kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over intrinsic parameters.

    Inputs:
      - channel_dict['H1']  = [channel_name, flow_ifo]
    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """
    exe = exe or which("BayesWavePost")
    if exe is None:
        print(" BayesWavePost not available, hard fail ")
        import sys
        sys.exit(0)
    frames_local = None

    ile_job = CondorDAGJob(universe="vanilla", executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)


    requirements =[]
    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    #
    # Add mandatory options
    ile_job.add_opt('checkpoint', '')
    ile_job.add_opt('bayesLine', '')
    ile_job.add_opt('cleanOnly', '')
    ile_job.add_opt('updateGeocenterPSD', '')
    ile_job.add_opt('Nchain', '20')
    ile_job.add_opt('Niter', '4000000')
    ile_job.add_opt('Nbayesline', '2000')
    ile_job.add_opt('dataseed', '1234')  # make reproducible

    ile_job.add_opt('trigtime', str(event_time))
    ile_job.add_opt('psdstart', str(event_time-(psd_length-2)))
    ile_job.add_opt('segment-start', str(event_time-(psd_length-2)))
    ile_job.add_opt('seglen', str(psd_length))
    ile_job.add_opt('srate', str(srate))



    #
    # Loop over IFOs
    # Not needed, can do one job per PSD
#    ile_job.add_opt("ifo","$(ifo)")
#    ile_job.add_opt("$(ifo)-cache",cache_file)
    for ifo in channel_dict:
        channel_name, channel_flow = channel_dict[ifo]
        ile_job.add_arg("--ifo "+ ifo)  # need to prevent overwriting!
        ile_job.add_opt(ifo+"-channel", ifo+":"+channel_name)
        ile_job.add_opt(ifo+"-cache", cache_file)
        ile_job.add_opt(ifo+"-flow", str(channel_flow))

    # Add lame initial argument
    if "output_file" in kwargs and kwargs["output_file"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["output_file"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
        del kwargs["output_file"]
        if "save_samples" in kwargs and kwargs["save_samples"] is True:
            ile_job.add_opt("save-samples", None)
            del kwargs["save_samples"]


    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 

    # Write requirements
    # From https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name


def write_psd_sub_BW_step0(tag='PSD_BW', exe=None, log_dir=None, ncopies=1,arg_str=None,request_memory=4096,arg_vals=None, transfer_files=None,transfer_output_files=None,use_singularity=False,use_osg=False,singularity_image=None,frames_dir=None,cache_file=None,channel_dict=None,psd_length=4,srate=4096,data_start_time=None,event_time=None,**kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over intrinsic parameters.

    Inputs:
      - channel_dict['H1']  = [channel_name, flow_ifo]
    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """
    exe = exe or which("BayesWave")
    if exe is None:
        print(" BayesWave not available, hard fail ")
        sys.exit(0)
    frames_local = None

    ile_job = CondorDAGJob(universe="vanilla", executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)


    requirements =[]
    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    #
    # Add mandatory options
    ile_job.add_opt('checkpoint', '')
    ile_job.add_opt('bayesLine', '')
    ile_job.add_opt('cleanOnly', '')
    ile_job.add_opt('updateGeocenterPSD', '')
    ile_job.add_opt('Nchain', '20')
    ile_job.add_opt('Niter', '4000000')
    ile_job.add_opt('Nbayesline', '2000')
    ile_job.add_opt('dataseed', '1234')  # make reproducible

    ile_job.add_opt('trigtime', str(event_time))
    ile_job.add_opt('psdstart', str(event_time-(psd_length-2)))
    ile_job.add_opt('segment-start', str(event_time-(psd_length-2)))
    ile_job.add_opt('seglen', str(psd_length))
    ile_job.add_opt('srate', str(srate))



    #
    # Loop over IFOs
    for ifo in channel_dict:
        channel_name, channel_flow = channel_dict[ifo]
        ile_job.add_arg("--ifo " + ifo)
        ile_job.add_opt(ifo+"-channel", ifo+":"+channel_name)
        ile_job.add_opt(ifo+"-cache", cache_file)
        ile_job.add_opt(ifo+"-flow", str(channel_flow))
        ile_job.add_opt(ifo+"-timeslide", str(0.0))


    # Add lame initial argument
    if "output_file" in kwargs and kwargs["output_file"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["output_file"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("output-file", "%s-%s.%s" % (ofname, uniq_str, ext))
        del kwargs["output_file"]
        if "save_samples" in kwargs and kwargs["save_samples"] is True:
            ile_job.add_opt("save-samples", None)
            del kwargs["save_samples"]


    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 

    # Write requirements
    # From https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name


def write_resample_sub(tag='resample', exe=None, file_input=None,file_output=None,universe="vanilla",arg_str='',log_dir=None, use_eos=False,ncopies=1, no_grid=False,**kwargs):
    """
    Write a submit file for launching a 'resample' job
       util_ResampleILEOutputWithExtrinsic.py

    """

    exe = exe or which("util_ResampleILEOutputWithExtrinsic.py")  # like cat, but properly accounts for *independent* duplicates. (Danger if identical). Also strips large errors

    ile_job = CondorDAGJob(universe=universe, executable=exe)
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    if not(arg_str is None or len(arg_str)<2):
        arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
        arg_str = arg_str.lstrip('-')
        ile_job.add_opt(arg_str,'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
#        ile_job.add_opt(arg_str[2:],'')  # because we must be idiotic in how we pass arguments, I strip off the first two elements of the line
    ile_job.add_opt('fname',file_input)
    ile_job.add_opt('fname-out',file_output)
    
    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file(file_output)

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')


    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name



def write_cat_sub(tag='cat', exe=None, file_prefix=None,file_postfix=None,
                  file_output=None, universe="vanilla",
                  arg_str='',log_dir=None, use_eos=False,ncopies=1,
                  no_grid=False, search_root='.', expected_batches=None,
                  events_per_batch=None, **kwargs):
    """
    Write a submit file for launching a 'resample' job
       util_ResampleILEOutputWithExtrinsic.py

    """

    exe = exe or which("find")  # like cat, but properly accounts for *independent* duplicates. (Danger if identical). Also strips large errors
    exe_switch = which("switcheroo")  # tool for patterend search-replace, to fix first line of output file

    cmdname = 'catjob.sh'
    # Condor expands macros only in submit-file fields, never inside the shell
    # script.  Pass BOTH the search root and output name as arguments.  Besides
    # avoiding bash command substitution for $(macroapprox), this lets callers
    # scope the input tree per model instead of running `find .` over a shared
    # top-level directory and mixing every model's posterior samples.
    with open(cmdname,'w') as f:
        f.write("#! /bin/bash\n")
        if expected_batches is not None and events_per_batch is not None:
            f.write("set -e -o pipefail\n")
            f.write("{ for ((batch=0; batch<$3; batch++)); do "
                    "event=$((batch*$4)); "
                    "for ((idx=0; idx<$4; idx++)); do "
                    "file=\"$1/EXTR_out-${event}.xml_${idx}_.dat\"; "
                    "if [ ! -s \"$file\" ]; then "
                    "echo \"catjob: missing expected input $file\" >&2; exit 1; fi; "
                    "cat \"$file\"; done; done; } | sort -r | uniq > \"$2\";\n")
        else:
            f.write(exe+"  \"$1\" -name '"+file_prefix+"*"+file_postfix+
                    "' -exec cat {} \\; | sort -r | uniq > \"$2\";\n")
        f.write(exe_switch + " 'm1 ' '# m1 ' \"$2\"")  # add standard prefix
        os.system("chmod a+x "+cmdname)

    ile_job = CondorDAGJob(universe=universe, executable='catjob.sh')
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")
    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True


    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)
    ile_job.add_arg(search_root or '.')
    ile_job.add_arg(file_output)
    if expected_batches is not None and events_per_batch is not None:
        ile_job.add_arg(str(expected_batches))
        ile_job.add_arg(str(events_per_batch))


#    ile_job.add_arg(" . -name '" + file_prefix + "*" +file_postfix+"' -exec cat {} \; ")
    
    #
    # Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name



def write_consolidate_distance_grids_sub(tag='consolidate_dgrid', exe=None,
                                          input_glob=None, file_output=None,
                                          search_dir='.', universe='local',
                                          log_dir=None, no_grid=False, **kwargs):
    """Consolidate per-event .dgrid (Plan A) / .dslice (Plan B) files.

    Wraps ``util_ConsolidateDistanceGrids.py``: writes a thin shell driver
    that runs the consolidator over ``input_glob`` (a find-style pattern, e.g.
    ``EXTR_out.xml_*_.dgrid``) in ``search_dir`` and emits the concatenated
    table at ``file_output``.  Mirrors ``write_cat_sub`` so it slots into the
    same post-extrinsic part of the DAG.
    """
    exe = exe or which("util_ConsolidateDistanceGrids.py")
    if not exe:
        exe = "util_ConsolidateDistanceGrids.py"

    cmdname = tag + '.sh'
    # IMPORTANT: do NOT 'cd' into search_dir relying on a $(macroiteration) in it.
    # Condor macros are substituted only inside .sub files, never inside the shell
    # script we write here, so a literal "$(macroiteration)" would reach bash as a
    # command substitution and expand to nothing (-> 'iteration__ile', no such dir).
    # Instead glob search_dir/input_glob directly: callers pass an iteration_*_ile
    # wildcard for search_dir, which matches the final-iteration directory regardless
    # of its number, with no macro substitution needed.
    search_pattern = os.path.join(search_dir, input_glob)
    with open(cmdname, 'w') as f:
        f.write("#! /bin/bash\n")
        f.write("set -e\n")
        # --allow-empty keeps the post-extrinsic job from failing the DAG if a
        # re-run already consumed the per-event files or none were produced.
        f.write(exe + " --input-glob '" + search_pattern + "'"
                " --output " + file_output + " --allow-empty\n")
    os.system("chmod a+x " + cmdname)

    ile_job = CondorDAGJob(universe=universe, executable=cmdname)
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES", '"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local", 'true')

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    uniq_str = "$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    _nw_req = _nonworker_extra_requirements()
    if _nw_req:
        ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in _nw_req))
    try:
        ile_job.add_condor_cmd('accounting_group', os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user', os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name


def write_convertpsd_sub(tag='convert_psd', exe=None, ifo=None,file_input=None,target_dir=None,arg_str='',log_dir=None,  universe='local',**kwargs):
    """
    Write script to convert PSD from one format to another.  Needs to be called once per PSD file being used.
    """

    exe = exe or which("convert_psd_ascii2xml")  # like cat, but properly accounts for *independent* duplicates. (Danger if identical). Also strips large errors
    ile_job = CondorDAGJob(universe=universe, executable=exe)

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    ile_job.add_opt("fname-psd-ascii",file_input)
    ile_job.add_opt("ifo",ifo)
    ile_job.add_arg("--conventional-postfix")
    
    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if not (target_dir is None):
        # Copy output PSD into place
        ile_job.add_condor_cmd("MY.PostCmd", '" cp '+ifo+'-psd.xml.gz ' + target_dir +'"')

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name


def write_joingrids_sub(tag='join_grids', exe=None, universe='vanilla', input_pattern=None,target_dir=None,output_base=None,log_dir=None,n_explode=1, gzip="/usr/bin/gzip", old_add=False, old_style_add=False,no_grid=False,extra_text='', **kwargs):
    """
    Write script to merge CIP 'overlap-grid-(iteration)-*.xml.gz  results.  Issue is that
    """
    default_add = "util_RandomizeOverlapOrder.py"
    if old_style_add:
        default_add = "igwn_ligolw_add"
    
    exe = exe or which(default_add)  
    if not(exe):
        exe = "igwn_ligolw_add"   # go back to fallback if there is a weird disaster -- eg we are using an old-style install before this was updated

    working_dir = log_dir.replace("/logs", '') # assumption about workflow/naming! Danger!

    # Hyperpipeline mode: emit a .dat composite via the EOS-style
    # head-line + cat | sort | uniq | shuf shell pattern.  XML helpers
    # (igwn_ligolw_add) are not used.
    _hpip_join = str(os.environ.get("RIFT_HYPERPIPELINE_FORMAT", "")).strip().lower() in ("1","true","yes","on")
    _suffix_join = "dat" if _hpip_join else "xml.gz"
    _shuffle_filter_join = None
    if _hpip_join:
        _shuffle_filter_join = which("shuf") or which("gshuf")
        if _shuffle_filter_join is None:
            _sort_join = which("sort")
            if _sort_join is not None:
                _shuffle_filter_join = _sort_join + " -R"
            else:
                _shuffle_filter_join = "cat"

    fname_out =target_dir + "/" +output_base + "." + _suffix_join
    if n_explode ==1:   # we are really doing a glob match
        fname_out = fname_out.replace('$(macroiteration)','$1')
        fname_out = fname_out.replace('$(macroiterationnext)','$2')
        alt_work_dir = working_dir.replace('$(macroiteration)','$1')
        alt_out = output_base.replace('$(macroiterationnext)','$2')
        extra_arg = ''
        if old_add:
            extra_arg = " --ilwdchar-compat "  # should never be used anymore
        with open("join_grids.sh",'w') as f:
            if _hpip_join:
                f.write("#! /bin/bash  \n")
                f.write(r"""
# merge hyperpipeline ASCII shards
{extra}
set -e
shopt -s nullglob
SHARDS=({work}/{out}*.{suf})
if [ ${{#SHARDS[@]}} -eq 0 ]; then
  echo "join_grids.sh: no input shards matched {work}/{out}*.{suf}" >&2
  exit 1
fi
# Header: take the first comment block from the first shard.
grep -E '^#' "${{SHARDS[0]}}" > {out_path}
# Body: every non-comment line from every shard, deduped + shuffled.
grep -hE -v '^#' "${{SHARDS[@]}}" | sort -u | {shuffle_filter} >> {out_path}
""".format(extra=extra_text, work=alt_work_dir, out=alt_out,
           suf=_suffix_join, out_path=fname_out,
           shuffle_filter=_shuffle_filter_join))
            else:
                f.write("#! /bin/bash  \n")
                f.write(r"""
# merge using glob command called from shell
{}
{}  {} --output {}  {}/{}*.xml.gz 
""".format(extra_text,exe,extra_arg,fname_out,alt_work_dir,alt_out))
        os.system("chmod a+x join_grids.sh")
        exe = target_dir + "/join_grids.sh"

    ile_job = CondorDAGJob(universe=universe, executable=exe)

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    if n_explode > 1:
        ile_job.add_arg("--output="+fname_out)


    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))
#    ile_job.set_stdout_file(fname_out)

#    ile_job.add_condor_cmd("MY.PostCmd",  ' "' + gzip + ' ' +fname_out + '"')

    explode_str = ""
    explode_str += " {}/{}.{} ".format(working_dir,output_base,_suffix_join)  # base result from fitting job
    if n_explode >1:
     for indx in np.arange(n_explode):
        explode_str+= " {}/{}-{}.{} ".format(working_dir,output_base,indx,_suffix_join)
        ile_job.add_arg(explode_str)
    else:
        ile_job.add_arg(" $(macroiteration) $(macroiterationnext) ")
#        explode_str += " {}/{}-*.xml.gz ".format(working_dir,output_base)  # if n_explode is 1 or 0, use a matching pattern 
#    ile_job.add_arg("overlap-grid*.xml.gz")  # working in our current directory
    
    if old_add and n_explode > 1:
        ile_job.add_opt("ilwdchar-compat",'')  # needed?

    ile_job.add_condor_cmd('getenv', default_getenv_value)

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name





def write_subdagILE_sub(tag='subdag_ile', full_path_name=True, exe=None, universe='vanilla', submit_file=None,input_pattern=None,target_dir=None,output_suffix=None,log_dir=None,sim_xml=None, **kwargs):

    """
    Write script to convert PSD from one format to another.  Needs to be called once per PSD file being used.
    """
    exe = exe or which("create_ile_sub_dag.py") 
    subfile = submit_file or 'ILE.sub'
    if full_path_name and target_dir:
        if subfile[0]!= '/': # if not already a full path
            subfile = target_dir + "/"+subfile

    ile_job = CondorDAGJob(universe=universe, executable=exe)

    ile_sub_name = tag + '.sub'
#    if full_path_name and target_dir:
#        ile_sub_name = target_dir +"/" + ile_sub_name
    ile_job.set_sub_file(ile_sub_name)

    ile_job.add_arg("--target-dir "+target_dir)
    ile_job.add_arg("--output-suffix "+output_suffix)
    ile_job.add_arg("--submit-script "+subfile)
    ile_job.add_arg("--macroiteration $(macroiteration)")
    ile_job.add_arg("--sim-xml "+sim_xml)

    working_dir = log_dir.replace("/logs", '') # assumption about workflow/naming! Danger!

    #
    # Logging options
    #
    uniq_str = "$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))
#    ile_job.set_stdout_file(fname_out)

#    ile_job.add_condor_cmd("MY.PostCmd",  ' "' + gzip + ' ' +fname_out + '"')

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")

    return ile_job, ile_sub_name


def write_calibration_uncertainty_reweighting_sub(tag='Calib_reweight', exe=None, log_dir=None, ncopies=1,request_memory=8192,time_marg=True,pickle_file=None,posterior_file=None,universe='vanilla',no_grid=False,ile_args=None,n_cal=100,use_osg=False,use_oauth_files=False,use_singularity=False,singularity_image=None,transfer_files=None,**kwargs):
    """
    Write a submit file for launching jobs to reweight final posterior samples due to calibration uncertainty 

    Inputs:
     - posterior samples, event pickle file (generated by Bilby)
    Outputs:
     - reweighted samples due to calibration uncertainty and corresponding weights
    """
    if use_singularity and (singularity_image == None)  :
        print(" FAIL : Need to specify singularity_image to use singularity ")
        sys.exit(0)
    if use_singularity and (transfer_files == None)  :
        print(" FAIL : Need to specify transfer_files to use singularity at present!  (we will append the prescript; you should transfer any PSDs as well as the grid file ")
        sys.exit(0)

    singularity_image_used = "{}".format(singularity_image) # make copy
    extra_files = []
    # Calibration reweighting is CPU-only.  A container-family capability
    # expression cannot be evaluated on a CPU slot, so collapse the family to
    # its explicitly configured fallback image (the same policy as CIP).
    # Never pass the manifest YAML itself to the container runtime.
    singularity_is_family = False
    singularity_container_universe = False
    singularity_container_image = None
    singularity_fallback_runtime = None
    if singularity_image and is_container_manifest(singularity_image):
        singularity_is_family = True
        _manifest = load_container_manifest(singularity_image)
        singularity_container_universe = bool(
            use_singularity and os.environ.get('RIFT_CONTAINER_UNIVERSE')
        )
        if singularity_container_universe:
            singularity_container_image = build_container_image_select(
                _manifest, request_gpu=False
            )
        else:
            singularity_fallback_runtime, _fb_transfer = build_fallback_single_image(
                _manifest
            )
            if _fb_transfer:
                extra_files += [_fb_transfer]
    elif singularity_image and 'osdf:' in singularity_image:
        singularity_image_used = "./{}".format(singularity_image.split('/')[-1])
        extra_files += [singularity_image]


    
    exe = exe or which("calibration_reweighting.py")
    if exe is None:
        print(" Calibration Reweighting code not available. ")
        sys.exit(0)
    if use_singularity:
        exe_base = os.path.basename(exe)
#        print((" Executable: name breakdown ", path_split, " from ", exe))
        singularity_base_exe_path = "/opt/lscsoft/rift/MonteCarloMarginalizeCode/Code/"  # should not hardcode this ...!
        if 'SINGULARITY_BASE_EXE_DIR' in list(os.environ.keys()) :
            singularity_base_exe_path = os.environ['SINGULARITY_BASE_EXE_DIR']
        else:
#            singularity_base_exe_path = "/opt/lscsoft/rift/MonteCarloMarginalizeCode/Code/"  # should not hardcode this ...!
            singularity_base_exe_path = "/usr/bin/"  # should not hardcode this ...!
        exe=singularity_base_exe_path + exe_base

    ile_job = CondorDAGJob(
        universe=("container" if singularity_container_universe else "vanilla"),
        executable=exe,
    )
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)
#    if not(request_disk is False):
#        ile_job.add_condor_cmd('request_disk', str(request_disk))


    requirements =[]
    # Containerization basics
    if use_singularity:
        # Compare to https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
        ile_job.add_condor_cmd('request_CPUs', str(1))
        ile_job.add_condor_cmd('transfer_executable', 'False')
        if singularity_container_universe:
            ile_job.add_condor_cmd("container_image", singularity_container_image)
        else:
            ile_job.add_condor_cmd("MY.SingularityBindCVMFS", 'True')
            if singularity_is_family:
                ile_job.add_condor_cmd(
                    "MY.SingularityImage", '"' + singularity_fallback_runtime + '"'
                )
            else:
                ile_job.add_condor_cmd(
                    "MY.SingularityImage", '"' + singularity_image_used + '"'
                )
        ile_job.add_condor_cmd("transfer_output_files", "weight_files")
        requirements.append("HAS_SINGULARITY=?=TRUE")
        print(" WARNING: cal reweighting requires bilby. Directories are moved to cal_evelopes")
#        os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
#       with open("uid_domain.txt", 'r') as f:
#            uid_domain = f.readline().strip()
#            requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
    if use_oauth_files:
        # we are using some authentication to retrieve files from the file transfer list, for example, from distributed hosts, not just submit. eg urls provided
            ile_job.add_condor_cmd('use_oauth_services',use_oauth_files)
    if use_singularity or use_osg:
            # Set up file transfer options
           ile_job.add_condor_cmd("when_to_transfer_output",'ON_EXIT')

    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    #
    # Add mandatory options
    pickle_file_arg = str(pickle_file)
    post_file_arg = str(posterior_file)
    if use_osg:
        transfer_files += [pickle_file_arg , post_file_arg]
        pickle_file_arg = os.path.basename(pickle_file_arg)
        post_file_arg = os.path.basename(post_file_arg)
        if os.path.exists('cal_envelopes'):
            transfer_files += ['./cal_envelopes'] # note initial dir configured so this will work
            ile_job.add_arg(" --use_local_cal_files ")
    ile_job.add_opt('data_dump_file', str(pickle_file_arg))
    ile_job.add_opt('posterior_sample_file', str(post_file_arg))
    ile_job.add_opt('number_of_calibration_curves', str(n_cal))
    ile_job.add_opt('reevaluate_likelihood', 'True')
    ile_job.add_opt('use_rift_samples', 'True')
    if time_marg:
        # problem with this argument: 'False' is often parsed as 'True' by argparsing (weird). Default is 'false'
        ile_job.add_opt('time_marginalization', str(time_marg))

    lmax=None
    approx=None
    if ile_args:
        ile_args_split = ile_args.split('--')
        fmin_list = []
        fmin_template = None
        for line in ile_args_split:
            line_split = line.split()
            if len(line_split)>1:
                if line_split[0] == 'fmin-ifo':
                    fmin_list += [line_split[1]]
                if line_split[0] == 'fmin-template':
                    fmin_template = line_split[1]
                elif line_split[0] == 'l-max':
                    lmax = int(line_split[1])
                elif line_split[0] == 'approx':
                    approx = line_split[1]
#        fmin = np.min(fmin_list)
        if fmin_template:
            ile_job.add_arg(" --fmin {} ".format(fmin_template))  # code will fail without this, and it is always written anyways, but 
        if lmax:
            ile_job.add_arg(" --l-max {} ".format(lmax))
        if approx:
            ile_job.add_arg(" --waveform_approximant {} ".format(approx))
    #
    # Add normal arguments
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    getenv_calmarg = 'PATH,PYTHONPATH,LIBRARY_PATH,LD_LIBRARY_PATH,*RIFT*' # local !
    if not(default_getenv_value == 'True'):
        ile_job.add_condor_cmd('getenv', default_getenv_value)
    else:
        ile_job.add_condor_cmd('getenv', getenv_calmarg)
    # use a smaller request initially, then increase. Should improve throughput
    ile_job.add_condor_cmd('request_memory', str(request_memory/2)+"M")
    ile_job.add_condor_cmd('retry_request_memory', str(request_memory)+"M")

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')

    # Write requirements
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # Write transfer file list.  Will handle any surrogates + pickle/container files.
    if not transfer_files is None:
        if not isinstance(transfer_files, list):
            fname_str=transfer_files  + ' '.join(extra_files)
        else:
            fname_str = ','.join(transfer_files+extra_files)
        fname_str=fname_str.strip()
        ile_job.add_condor_cmd('transfer_input_files', fname_str)
        ile_job.add_condor_cmd('should_transfer_files','YES')

    # Stream log info
    if not ('RIFT_NOSTREAM_LOG' in os.environ):
        ile_job.add_condor_cmd("stream_error",'True')
        ile_job.add_condor_cmd("stream_output",'True')
    
    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
         print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name

def bilby_prior_dict_string_from_mc_q(mc_range,dmax_Mpc):
    out_str = """chirp-mass: bilby.gw.prior.UniformInComponentsChirpMass(minimum={}, maximum={}, name='chirp_mass', boundary=None), mass-ratio: bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.05, maximum=1.0, name='mass_ratio', latex_label='$q$', unit=None, boundary=None), mass-1: Constraint(minimum=1, maximum=1000, name='mass_1', latex_label='$m_1$', unit=None), mass-2: Constraint(minimum=1, maximum=1000, name='mass_2', latex_label='$m_2$', unit=None), a-1: Uniform(minimum=0, maximum=0.99, name='a_1', latex_label='$a_1$', unit=None, boundary=None), a-2: Uniform(minimum=0, maximum=0.99, name='a_2', latex_label='$a_2$', unit=None, boundary=None), tilt-1: Sine(minimum=0, maximum=3.141592653589793, name='tilt_1'), tilt-2: Sine(minimum=0, maximum=3.141592653589793, name='tilt_2'), phi-12: Uniform(minimum=0, maximum=6.283185307179586, name='phi_12', boundary='periodic'), phi-jl: Uniform(minimum=0, maximum=6.283185307179586, name='phi_jl', boundary='periodic'), luminosity-distance: PowerLaw(alpha=2, minimum=10, maximum={}, name='luminosity_distance', latex_label='$d_L$', unit='Mpc', boundary=None), theta-jn: Sine(minimum=0, maximum=3.141592653589793, name='theta_jn'), psi: Uniform(minimum=0, maximum=3.141592653589793, name='psi', boundary='periodic'), phase: Uniform(minimum=0, maximum=6.283185307179586, name='phase', boundary='periodic'), dec: Cosine(name='dec'), ra: Uniform(name='ra', minimum=0, maximum=2 * np.pi, boundary='periodic')
""".format(mc_range[0],mc_range[1],dmax_Mpc)
    out_str = "{" + out_str.rstrip() + "}"
    return out_str

def write_bilby_pickle_sub(tag='Bilby_pickle', exe=None, universe='local', log_dir=None, ncopies=1,request_memory=4096,bilby_ini_file=None,no_grid=False,frames_dir=None,cache_file=None,ile_args=None,**kwargs):
    """
    Write a submit file for launching a job to generate a pickle file based off a bilby ini file; needed for  reweight final posterior samples due to calibration uncertainty
    
    Inputs:
     - bilby ini file
    Outputs:
     - pickle file of event settings; needed as input for calibration reweighting

     Notes:
       - local universe is generally safer: we need access to frame files in a standard location (typically datafind returns cvmfs, etc). That may not be available on remote nodes.
    """
    exe = exe or which("bilby_pipe_generation")
    if exe is None:
        print(" Pickle generation code unavailable. ")
        sys.exit(0)
    ile_job = CondorDAGJob(universe=universe, executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")


    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    #Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))


    # Add manual options for input, output.  Hopefully this all happens in order as needed, if not we will just concatenate
    # 
    ile_job.add_arg(str(bilby_ini_file)) # needs to be a bilby ini file for the particular event being analyzed
    ile_job.add_arg(' --data-dump-file calmarg/data/calmarg_data_dump.pickle')

    # Problem: bilby ini file may not have 'data-dict', in which case we need to backstop it with data from 'frames_dir' or 'cache_file'
    # Problem: bilby ini file does not have sections.
    # Workaround: https://stackoverflow.com/questions/2885190/using-configparser-to-read-a-file-without-section-name
    config = configparser.ConfigParser()
    config.optionxform=str # force preserve case! Important for --choose-data-LI-seglen
    with open(bilby_ini_file) as stream:
        config.read_string("[top]\n" + stream.read())
        bilby_items = dict(config["top"])
        # Backstop horrible parsing situations where it returns a string and not dict
        if not(isinstance(bilby_items['channel-dict'], dict)):
            # Safer string parsing - in case no comma at end, etc
            bilby_items['channel-dict'] = bilby_ish_string_to_dict(bilby_items['channel-dict'])
            # base_list=bilby_items['channel-dict'][1:-1].split(',')[:-1]
            # base_dict = {}
            # for item in base_list:
            #     if item:
            #        key,value =item.split(':')
            #        key = key.lstrip()
            #        base_dict[key] = value
            # bilby_items['channel-dict'] = base_dict
        ifo_list = list(bilby_items['channel-dict'])  # PSDs must be listed, implicitly provides all ifos
    # remove entries with the None keyword, as misleading
    dict_names = list(bilby_items)
    for name in dict_names:
        if bilby_items[name] == 'None':
            del bilby_items[name]
    if not('data-dict' in bilby_items):
        bilby_data_dict = {}
        if cache_file:
            print(" calmarg: bilby ini file does not have data_dict, attempting to identify data from (host) cache file: {} ".format(cache_file))
            cache_lines = np.loadtxt(cache_file,dtype=str)
            if len(ifo_list)==1 and len(cache_lines.shape)==1:
                ifo = cache_lines[0] + '1'
                bilby_data_dict[ifo] = cache_lines[-1].replace('file://localhost','')
            else:
                if len(cache_lines) <= len(ifo_list):
                    for indx in np.arange(len(cache_lines)):
                        ifo = cache_lines[indx][0]+"1"
                        bilby_data_dict[ifo] = cache_lines[indx][-1].replace('file://localhost','')
                else:
                    import glob
                    print(" WARNING: cache file ideallly contain one line per IFO to identify files in this approach")
                    if  not(frames_dir) or not os.path.exists('./frames_dir'):
                        print(" WARNING: Backstop method being applied - regenerating frames into frames_dir")
                        shutil.copyfile(cache_file, 'local.cache')
                        os.system("util_ForOSG_MakeTruncatedLocalFramesDir.sh .")
                    fnames_gwf = list(glob.glob(frames_dir+"/*.gwf")  )
                    # get dictionary matching files
                    for name in fnames_gwf:
                        this_frame_ifo = None
                        for ifo in ifo_list:
                            if name.startswith(frames_dir+"/{}-".format(ifo)):
                                this_frame_ifo=ifo
                        bilby_data_dict[ifo] = this_frame_ifo
        elif frames_dir:  # Danger : this directory might be EMPTY and generated at runtile
            import glob
            print(" calmarg: bilby ini file does not have data_dict, attempting to identify data from directory: {} ".format(frames_dir))
            fnames_gwf = list(glob.glob(frames_dir+"/*.gwf")  )
            # get dictionary matching files
            for name in fnames_gwf:
                this_frame_ifo = None
                for ifo in ifo_list:
                    if name.startswith(frames_dir+"/{}-".format(ifo)):
                        this_frame_ifo=ifo
                bilby_data_dict[ifo] = this_frame_ifo
            if len(list(bilby_data_dict)) ==0 :
                print("  Failed to find files in frames_dir, warning! ")
        else:
            print(" ==== WARNING FALLTHROUGH : calmarg attempting to identify correct frame files to use but falling back to 'magic' options from bilby ===")
        # add to command-line arguments, IF NONEMPTY.  Otherwise we're stuck, and we have to hope magic works
        if len(list(bilby_data_dict))>0:
            data_argstr = '{}'.format(bilby_data_dict)
            data_argstr = '  --data-dict ""{}""  '.format(data_argstr.replace(' ',''))  # double "" because we are in a condor submit script!  Annoying but seemt to be correct
            ile_job.add_arg(data_argstr)
        else:
            print(" ==== WARNING FALLTHROUGH : calmarg failed to pull out options  ===",bilby_data_dict,bilby_items)

    # make LOCAL COPIES OF CAL ENVELOPES with STANDARD NAMES - facilitate remote/OSG use
    if 'spline-calibration-envelope-dict' in bilby_items:
        spline_dict = bilby_ish_string_to_dict(bilby_items['spline-calibration-envelope-dict'])
        if not os.path.exists('cal_envelopes'):
            os.mkdir('cal_envelopes')
        for ifo in spline_dict:
            shutil.copyfile(spline_dict[ifo], 'cal_envelopes/{}.txt'.format(ifo))

    # Other required settings from ILE
    # approximant: if ile_args present, ALWAYS parse it and set it that way, so we are consistent with our own analysis
    if ile_args:
        approx = bilby_items['waveform-approximant']
        ile_args_split = ile_args.split('--')
        start_time =None
        end_time=None
        trigger_time =None
        rift_window_shape=None    # remember this is a dimensionless number, not a time
        rift_srate =None
        fmin_list = []
        channel_list=[]
        fmax=None
        for line in ile_args_split:
            line_split = line.split()
            if len(line_split)>1:
                if line_split[0]=='approx':
                    approx = line_split[1]
                elif line_split[0] == 'event-time':
                    event_time = float(line_split[1])
                elif line_split[0] == 'data-start-time':
                    start_time = float(line_split[1])
                elif line_split[0] == 'data-end-time':
                    end_time = float(line_split[1])
                elif line_split[0] == 'window-shape':
                    rift_window_shape = float(line_split[1])
                elif line_split[0] == 'srate':
                    rift_srate = int(float(line_split[1]))  # safety
                elif line_split[0] == 'fmin-ifo':
                    fmin_list += [line_split[1]]
                elif line_split[0] == 'fmax':
                    fmax = int(float(line_split[1]))  # safety
                elif line_split[0] == 'channel-name':
                    channel_list += [line_split[1]]
        ile_job.add_arg(" --waveform-approximant {} ".format(approx))
        if rift_srate:
            ile_job.add_arg(" --sampling-frequency {} ".format(rift_srate))
        if event_time:
            ile_job.add_arg(" --trigger-time {} ".format(event_time))
        # t_tukey
        t_tukey = (end_time-start_time)*rift_window_shape/2   # basically the fraction of time not in the window; see formula in helper
        ile_job.add_arg(" --tukey-roll-off {} ".format(t_tukey))
        # channel list
        channel_dict ={}
        for channel_id in channel_list:
            if '=' in channel_id:
                ifo, channel_name = channel_id.split('=')
                channel_dict[ifo] = channel_name
        channel_argstr = '{}'.format(channel_dict)
        channel_argstr = '  --channel-dict ""{}""  '.format(channel_argstr.replace(' ',''))
        ile_job.add_arg(channel_argstr)
        # fmin
        if len(fmin_list)>0:
            fmin_dict = {}
            for fmin_id in fmin_list:
                if '=' in fmin_id:
                    ifo, fmin = fmin_id.split('=')
                    fmin_dict[ifo] = float(fmin)
            fmin_argstr = '{}'.format(fmin_dict)
            fmin_argstr = '  --minimum-frequency ""{}""  '.format(fmin_argstr.replace(' ',''))  # inside condor
            ile_job.add_arg(fmin_argstr)
            # fmax.  Use previous to get ifo list
            if fmax:
                fmax_dict = {}
                for ifo in fmin_dict:
                    fmax_dict[ifo] =fmax
                fmax_argstr = '{}'.format(fmax_dict)
                fmax_argstr = '  --maximum-frequency ""{}""  '.format(fmax_argstr.replace(' ',''))
                ile_job.add_arg(fmax_argstr)

    # Add outdir, label so we can control filename for output
    ile_job.add_arg(" --outdir calmarg ")
    ile_job.add_arg(" --label calmarg ")

    #
    # Add normal arguments
    # Note these need to appear *after* the bilby ini file
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))


    # getenv: use default, BUT want to check for datafind so it is passed!
    #
    pickle_getenv_value = str(default_getenv_value) # force re-create
    if not(pickle_getenv_value == 'True') and not('DATAFIND' in pickle_getenv_value):
        names_datafind = []
        for name in os.environ:
            if 'DATAFIND' in name:
                names_datafind.append(name)
        if len(names_datafind)>0:
            pickle_getenv_value= default_getenv_value +',' + ",".join(names_datafind)
    ile_job.add_condor_cmd('getenv', pickle_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M")

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True

    # Write requirements
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
         print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name

def write_comov_distance_reweighting_sub(tag='Comov_dist', comov_distance_reweighting_exe=None, reweight_location=None, universe='vanilla', log_dir=None, ncopies=1,request_memory=4096,posterior_file=None,no_grid=False,**kwargs):
    """
    Write a submit file for launching a job to generate reweight posterior samples to reflect a comoving distance prior
    
    Inputs:
     - posterior samples in h5 format
    Outputs:
     - reweighted samples in h5 format
    """
    exe = comov_distance_reweighting_exe or which("make_uni_comov_skymap.py")
    if exe is None:
        print(" Comoving distance reweighting code unavailable. ")
        sys.exit(0)
    ile_job = CondorDAGJob(universe=universe, executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")


    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    # Add manual options for input, output
    ile_job.add_opt('resampled-file', str(reweight_location))
    ile_job.add_arg(str(posterior_file)) # needs to be a bilby ini file for the particular event being analyzed

    #
    #Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))



    #
    # Add normal arguments
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M")

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')


    # Write requirements
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
         print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name

def write_convert_ascii_to_h5_sub(tag='Convert_ascii2h5', convert_ascii_to_h5_exe=None,output_file=None, universe='vanilla', log_dir=None, ncopies=1,request_memory=4096,posterior_file=None,no_grid=False,**kwargs):
    """
    Converts posterior samples file from ascii to h5 format
    
    Inputs:
     - posterior samples in ascii format
    Outputs:
     - posterior samples in h5 format
    """
    exe = convert_ascii_to_h5_exe or which("convert_output_format_ascii2h5.py")
    if exe is None:
        print(" Converting code unavailable. ")
        sys.exit(0)
    ile_job = CondorDAGJob(universe=universe, executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies
    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")


    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    # Add manual options for input, output
    ile_job.add_opt('output-file', str(output_file))
    ile_job.add_opt('posterior-file', str(posterior_file))
#    ile_job.add_arg(str(posterior_file)) # needs to be a bilby ini file for the particular event being analyzed

    #
    #Logging options
    #
    uniq_str = "$(macromassid)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))



    #
    # Add normal arguments
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M")

    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True

    # Write requirements
    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
         print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")


    return ile_job, ile_sub_name


def write_hyperpost_sub(tag='HYPER', exe=None, input_net='all.marg_net',output='output-samples',universe="vanilla",out_dir=None,log_dir=None, ncopies=1,arg_str=None,request_memory=8192,arg_vals=None, no_grid=False,request_disk=False, transfer_files=None,transfer_output_files=None,use_singularity=False,use_osg=False,use_simple_osg_requirements=False,singularity_image=None,max_runtime_minutes=None,condor_commands=None,**kwargs):
    """
    Write a submit file for launching jobs to marginalize the likelihood over hyperparameters.
    Almost identical to CIP 

    Inputs:
    Outputs:
        - An instance of the CondorDAGJob that was generated for ILE
    """

    if use_singularity and (singularity_image == None)  :
        print(" FAIL : Need to specify singularity_image to use singularity ")
        sys.exit(0)
    if use_singularity and (transfer_files == None)  :
        print(" FAIL : Need to specify transfer_files to use singularity at present!  (we will append the prescript; you should transfer any PSDs as well as the grid file ")
        sys.exit(0)


    exe = exe or which("util_ConstructEOSPosterior.py")
    if use_singularity:
        path_split = exe.split("/")
        print((" Executable: name breakdown ", path_split, " from ", exe))
        singularity_base_exe_path = "/usr/bin/"  # should not hardcode this ...!
        if 'SINGULARITY_BASE_EXE_DIR' in list(os.environ.keys()) :
            singularity_base_exe_path = os.environ['SINGULARITY_BASE_EXE_DIR']
        exe=singularity_base_exe_path + path_split[-1]
        if path_split[-1] == 'true':  # special universal path for /bin/true, don't override it!
            exe = "/usr/bin/true"
    ile_job = CondorDAGJob(universe=universe, executable=exe)
    # This is a hack since CondorDAGJob hides the queue property
    ile_job._CondorJob__queue = ncopies


    # no grid
    if no_grid:
        ile_job.add_condor_cmd("MY.DESIRED_SITES",'"nogrid"')
        ile_job.add_condor_cmd("MY.flock_local",'true')
        try:
            os.system("condor_config_val UID_DOMAIN > uid_domain.txt")
            with open("uid_domain.txt", 'r') as f:
                uid_domain = f.readline().strip()
                requirements.append(' UidDomain =?= "{}"'.format(uid_domain))
        except:
            True

    requirements=[]
    if universe=='local':
        requirements.append("IS_GLIDEIN=?=undefined")

    ile_sub_name = tag + '.sub'
    ile_job.set_sub_file(ile_sub_name)

    #
    # Add options en mass, by brute force
    #
    arg_str = arg_str.lstrip() # remove leading whitespace and minus signs
    arg_str = arg_str.lstrip('-')
    ile_job.add_opt(arg_str,'')  

    ile_job.add_opt("fname", input_net)
    ile_job.add_opt("fname-output-samples", out_dir+"/"+output)
    ile_job.add_opt("fname-output-integral", out_dir+"/"+output)

    #
    # Macro based options.
    #     - select EOS from list (done via macro)
    #     - pass spectral parameters
    #

    #
    # Logging options
    #
    uniq_str = "$(macroevent)-$(cluster)-$(process)"
    ile_job.set_log_file("%s%s-%s.log" % (log_dir, tag, uniq_str))
    ile_job.set_stderr_file("%s%s-%s.err" % (log_dir, tag, uniq_str))
    ile_job.set_stdout_file("%s%s-%s.out" % (log_dir, tag, uniq_str))

    if "fname_output_samples" in kwargs and kwargs["fname_output_samples"] is not None:
        #
        # Need to modify the output file so it's unique
        #
        ofname = kwargs["fname_output_samples"].split(".")
        ofname, ext = ofname[0], ".".join(ofname[1:])
        ile_job.add_file_opt("fname-output-samples", "%s-%s.%s" % (ofname, uniq_str, ext))

    #
    # Add normal arguments
    # FIXME: Get valid options from a module
    #
    for opt, param in list(kwargs.items()):
        if isinstance(param, list) or isinstance(param, tuple):
            # NOTE: Hack to get around multiple instances of the same option
            for p in param:
                ile_job.add_arg("--%s %s" % (opt.replace("_", "-"), str(p)))
        elif param is True:
            ile_job.add_opt(opt.replace("_", "-"), None)
        elif param is None or param is False:
            continue
        else:
            ile_job.add_opt(opt.replace("_", "-"), str(param))

    if not use_osg:
        ile_job.add_condor_cmd('getenv', default_getenv_value)
    ile_job.add_condor_cmd('request_memory', str(request_memory)+"M") 
    if not(request_disk is False):
        ile_job.add_condor_cmd('request_disk', str(request_disk)) 
    # To change interactively:
    #   condor_qedit
    # for example: 
    #    for i in `condor_q -hold  | grep oshaughn | awk '{print $1}'`; do condor_qedit $i RequestMemory 30000; done; condor_release -all 

    requirements = []
    if use_singularity:
        # Compare to https://github.com/lscsoft/lalsuite/blob/master/lalinference/python/lalinference/lalinference_pipe_utils.py
        ile_job.add_condor_cmd('request_CPUs', str(1))
        ile_job.add_condor_cmd('transfer_executable', 'False')
        ile_job.add_condor_cmd("MY.SingularityBindCVMFS", 'True')
        ile_job.add_condor_cmd("MY.SingularityImage", '"' + singularity_image + '"')
        requirements.append("HAS_SINGULARITY=?=TRUE")

    if use_osg:
           # avoid black-holing jobs to specific machines that consistently fail. Uses history attribute for ad
           ile_job.add_condor_cmd('periodic_release','(HoldReasonCode == 45) && (HoldReasonSubCode == 0)')
           ile_job.add_condor_cmd('job_machine_attrs','Machine')
           ile_job.add_condor_cmd('job_machine_attrs_history_length','4')
#           for indx in [1,2,3,4]:
#               requirements.append("TARGET.GLIDEIN_ResourceName=!=MY.MachineAttrGLIDEIN_ResourceName{}".format(indx))
           if "OSG_DESIRED_SITES" in os.environ:
               ile_job.add_condor_cmd('+DESIRED_SITES',os.environ["OSG_DESIRED_SITES"])
           if "OSG_UNDESIRED_SITES" in os.environ:
               ile_job.add_condor_cmd('+UNDESIRED_SITES',os.environ["OSG_UNDESIRED_SITES"])
           # Some options to automate restarts, acts on top of RETRY in dag
    if use_singularity or use_osg:
            # Set up file transfer options
           ile_job.add_condor_cmd("when_to_transfer_output",'ON_EXIT')

           # Stream log info
           if not ('RIFT_NOSTREAM_LOG' in os.environ):
               ile_job.add_condor_cmd("stream_error",'True')
               ile_job.add_condor_cmd("stream_output",'True')


    requirements += _nonworker_extra_requirements()
    ile_job.add_condor_cmd('requirements', '&&'.join('({0})'.format(r) for r in requirements))

    # Stream log info: always stream CIP error, it is a critical bottleneck
    if True: # not ('RIFT_NOSTREAM_LOG' in os.environ):
        ile_job.add_condor_cmd("stream_error",'True')
        ile_job.add_condor_cmd("stream_output",'True')

    try:
        ile_job.add_condor_cmd('accounting_group',os.environ['LIGO_ACCOUNTING'])
        ile_job.add_condor_cmd('accounting_group_user',os.environ['LIGO_USER_NAME'])
    except:
        print(" LIGO accounting information not available.  You must add this manually to integrate.sub !")
        
    
    if not transfer_files is None:
        if not isinstance(transfer_files, list):
            fname_str=transfer_files
        else:
            fname_str = ','.join(transfer_files)
        fname_str=fname_str.strip()
        ile_job.add_condor_cmd('transfer_input_files', fname_str)
        ile_job.add_condor_cmd('should_transfer_files','YES')

    # Periodic remove: kill jobs running longer than max runtime
    # https://stackoverflow.com/questions/5900400/maximum-run-time-in-condor
    if not(max_runtime_minutes is None):
        remove_str = 'JobStatus =?= 2 && (CurrentTime - JobStartDate) > ( {})'.format(60*max_runtime_minutes)
        ile_job.add_condor_cmd('periodic_remove', remove_str)


    ###
    ### SUGGESTION FROM STUART (for later)
    # request_memory = ifthenelse( (LastHoldReasonCode=!=34 && LastHoldReasonCode=!=26), InitialRequestMemory, int(1.5 * NumJobStarts * MemoryUsage) )
    # periodic_release = ((HoldReasonCode =?= 34) || (HoldReasonCode =?= 26))
    # This will automatically release a job that is put on hold for using too much memory with a 50% increased memory request each tim.e
    if condor_commands is not None:
        for cmd, value in condor_commands.items():
            ile_job.add_condor_cmd(cmd, value)


    return ile_job, ile_sub_name
