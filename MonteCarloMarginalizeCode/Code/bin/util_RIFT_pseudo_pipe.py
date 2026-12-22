#! /usr/bin/env python
#
# GOAL
#
#
# HISTORY
#   - Based on testing_archival_and_pseudo_online/scripts/setup_analysis_gracedb_event.py  in  richard-oshaughnessy/rapid_pe_nr_review_o3.git
#
# EXAMPLES
#    Here, <EXE> refers to the name given to this code
#  - Reproduce argument sequence of lalinference_pipe
#       <EXE>  --use-ini `pwd`/test.ini --use-coinc `pwd`/coinc.xml --use-rundir `pwd`/test --use-online-psd-file `pwd`/psd.xml.gz
#  - Run on events with full automation 
#       <EXE> --gracedb-id G329483 --approx NRHybSur3dq8 --l-max 4


import numpy as np
import argparse
import re
import shlex
import subprocess
import os
import sys
import lal
import lalsimulation as lalsim
import RIFT.lalsimutils as lalsimutils
import configparser as ConfigParser

if ( 'RIFT_LOWLATENCY'  in os.environ):
    assume_lowlatency = True
else:
    assume_lowlatency=False

# Backward compatibility
from RIFT.misc.dag_utils import which
# Adapted from O4d 6d409f7f5: validate at build time and check emitted bytes.
from RIFT.likelihood.q_time_pregrid import (
    Q_TIME_PREGRID_CHOICES, validate_q_time_pregrid_factor,
    refuse_unhonourable_q_time_pregrid, refuse_unless_q_time_pregrid_emitted)
from RIFT.misc.cip_pipeline import flag_final_group_unique, configure_eccentricity_prior
ligolw_prefix = 'igwn_'
if not(which(ligolw_prefix + "ligolw_add")):
    ligolw_prefix = ''


    
import shutil

# Default setup assumes the underlying sampling will be *cartesian* 
# for a precessing binary.  Change as appropriate if the underlying helper changes to be more sensible.
prior_args_lookup={}
prior_args_lookup["default"] =""
prior_args_lookup["volumetric"] =""
prior_args_lookup["uniform_mag_prec"] =" --pseudo-uniform-magnitude-prior "
prior_args_lookup["uniform_aligned"] =""
prior_args_lookup["zprior_aligned"] =" --aligned-prior alignedspin-zprior"

typical_bns_range_Mpc = {}
typical_bns_range_Mpc["O1"] = 100 
typical_bns_range_Mpc["O2"] = 100 
typical_bns_range_Mpc["O3"] = 130
observing_run_time ={}
observing_run_time["O1"] = [1126051217,1137254417] # https://www.gw-openscience.org/O1/
observing_run_time["O2"] = [1164556817,1187733618] # https://www.gw-openscience.org/O2/
observing_run_time["O3"] = [1230000000,1430000000] # Completely made up boundaries, for now
def get_observing_run(t):
    for run in observing_run_time:
        if  t > observing_run_time[run][0] and t < observing_run_time[run][1]:
            return run
    print( " No run available for time ", t, " in ", observing_run_time)
    return None

def unsafe_config_get(config,args,verbose=False):
    if verbose:
        print( " Retrieving ", args)
        print( " Found ",eval(config.get(*args)))
    return eval( config.get(*args))


def format_gps_time(tval):
    if isinstance(tval,str):
        return tval
    if tval is None:
        return "0"
    str_out = "{:.5f}".format(float(tval))
    return str_out

def retrieve_event_from_coinc(fname_coinc):
    from igwn_ligolw import lsctables, table, utils
    from RIFT import lalsimutils
    event_dict ={}
    samples = lsctables.SnglInspiralTable.get_table(utils.load_filename(fname_coinc,contenthandler=lalsimutils.cthdler))
    event_duration=4  # default
    ifo_list = []
    snr_list = []
    tref_list = []
    for row in samples:
        m1 = row.mass1
        m2 = row.mass2
        ifo_list.append(row.ifo)
        snr_list.append(row.snr)
        tref_list.append(row.end_time + 1e-9*row.end_time_ns)
        try:
            event_duration = row.event_duration # may not exist
        except:
            print( " event_duration field not in XML ")
    event_dict["m1"] = row.mass1
    event_dict["m2"] = row.mass2
    event_dict["s1z"] = row.spin1z
    event_dict["s2z"] = row.spin2z
    if hasattr(row, 'alpha4'):
        event_dict["eccentricity"] = row.alpha4
        if hasattr(row, 'alpha'):
            event_dict["meanPerAno"] = row.alpha
        else:
            event_dict["meanPerAno"] = None
    else:
        event_dict["eccentricity"] = None
        event_dict["meanPerAno"] = None
    event_dict["IFOs"] = list(set(ifo_list))
    max_snr_idx = snr_list.index(max(snr_list))
    event_dict['SNR'] = snr_list[max_snr_idx]
    event_dict['tref'] = tref_list[max_snr_idx]
    return event_dict


def _psi_j_ile_flags(line, parser):
    """Check every sampler request before optparse can keep only the last."""
    tokens = shlex.split(line)
    flags = {token.split("=", 1)[0] for token in tokens}
    for i, token in enumerate(tokens):
        option, sep, method = token.partition("=")
        if option == "--sampler-method":
            if not sep:
                method = tokens[i + 1] if i + 1 < len(tokens) else None
            if method != "AV":
                parser.error("--ile-sample-psi-j requires --sampler-method AV in ILE arguments")
    if {"--inclination", "--inclination-cosine-sampler"} <= flags:
        parser.error("--ile-sample-psi-j cannot combine an --inclination pin with --inclination-cosine-sampler")
    conflicts = flags.intersection({"--psi", "--limit-psi", "--psi-marginalization",
                                    "--internal-rotate-phase", "--rotation-slow", "--freqresponse",
                                    "--zero-likelihood", "--no-adapt"})
    if conflicts:
        parser.error("--ile-sample-psi-j conflicts with " + ", ".join(sorted(conflicts)))
    return flags


def _equatorial_sky_pins(line):
    """Pin physical angles, even if the helper proposed a transformed sky."""
    if not re.search(r"(?<!\S)--(?:right-ascension|declination)(?=[=\s])", line):
        return line
    # Keep the original quoting of other values, e.g. waveform dictionaries
    # and Condor macros. Strip only complete worker options.
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    parts = []
    start = 0
    for token in lexer:
        end = lexer.instream.tell()
        parts.append((token, line[start:end]))
        start = end
    flags = {token.split("=", 1)[0] for token, _ in parts}
    if not flags.intersection({"--right-ascension", "--declination"}):
        return line
    drop = {"--internal-sky-network-coordinates", "--internal-sky-network-coordinates-raw"}
    if "--declination" in flags:
        drop.add("--declination-cosine-sampler")
    return "".join(raw for token, raw in parts if token not in drop)


def unsafe_parse_arg_string(my_argstr,match):
    arglist  = [x for x in my_argstr.split("--") if len(x)>0]
    for x in arglist:
        if match in x:
            return x
    return None
def unsafe_parse_arg_string_dict(my_argstr):
    arglist  = [x for x in my_argstr.split("--") if len(x)>0]
    dict_return = {}
    for x in arglist:
        net = x.split(' ')
        if len(net)>0:
            dict_return[net[0]] = net[1]
    return dict_return



parser = argparse.ArgumentParser()
parser.add_argument("--skip-reproducibility",action='store_true')
parser.add_argument("--use-production-defaults",action='store_true',help="Use production defaults. Intended for use with tools like asimov or by nonexperts who just want something to run on a real event.  Will require manual setting of other arguments!")
parser.add_argument("--use-subdags",action='store_true',help="Use CEPP_Alternate instead of CEPP_BasicIteration. Note this writes an adaptively-sized DAG each iteration, but doesn't otherwise optimize yet.")
parser.add_argument("--ledger-run",action='store_true',help="Replace the iteration loop by one CuPy resident ledger run (RIFT/ledger/DESIGN_ledger_run.md): writes a BasicIteration-free DAG that runs rift-run on this run directory's ILE arguments and final CIP prior. Restricted to --ile-sampler-method AV; supports --add-extrinsic and --use-osg.")
parser.add_argument("--ledger-run-pilots",default=1,type=int,help="Under --ledger-run, number of pilot jobs sharing the run (default 1).")
parser.add_argument("--ledger-run-args",default="",type=str,help="Extra arguments for rift-run under --ledger-run, as one string (for example '--budget 3300 --engines 2').")
parser.add_argument("--use-ile-subdags",action='store_true',help="Use ILE subdag system (new)")
parser.add_argument("--bilby-ini-file",default=None,type=str,help="Pass ini file for parsing. Intended to use for calibration reweighting. Full path recommended")
parser.add_argument("--bilby-pickle-file",default=None,type=str,help="Bilby Pickle file with event settings. Intended to use for calibration reweighting. Full path recommended")
parser.add_argument("--use-ini",default=None,type=str,help="Pass ini file for parsing. Intended to reproduce lalinference_pipe functionality. Overrides most other arguments. Full path recommended")
parser.add_argument("--use-rundir",default=None,type=str,help="Intended to reproduce lalinference_pipe functionality. Must be absolute path.")
parser.add_argument("--use-online-psd-file",default=None,type=str,help="Provides specific online PSD file, so no downloads are needed")
parser.add_argument("--use-coinc",default=None,type=str,help="Intended to reproduce lalinference_pipe functionality")
parser.add_argument("--manual-ifo-list",default=None,type=str,help="Overrides IFO list normally retrieve by event ID.  Use with care (e.g., glitch studies) or for events specified with --event-time.")
parser.add_argument("--online",action='store_true')
parser.add_argument("--calibration-reweighting",action='store_true',help="Option to add job to DAG to reweight posterior samples due to calibration uncertainty.")
parser.add_argument("--calibration-reweighting-adaptive", action="store_true",
                    help="Learn a calibration proposal for the posterior reweighting stage.")
parser.add_argument("--calibration-reweighting-envelope-directory",
                    help="Directory containing IFO.txt envelopes for adaptive OSG with a Bilby pickle.")
parser.add_argument("--calibration-reweighting-batchsize",type=int,default=None,help="If not 'None', tries to group the final set of points based on jobs of a fixed size")
parser.add_argument("--calibration-reweighting-count",type=int,default=None,help="If not 'None', the number of calibration curves to request when marginalizing. Default is 100")
parser.add_argument("--calibration-reweighting-initial-extra-args",type=str,default=None,help="If not 'None', pass through. One argument targets effective sample size, other duplicates inoutput")
parser.add_argument("--calibration-reweighting-extra-args",type=str,default=None,help="If not 'None', pass through. One argument targets effective sample size, other duplicates inoutput")
parser.add_argument("--calibration-reweighting-osg",action='store_true',help="Attempt to use settings for OSG for cal reweighting. Remove after developed")
parser.add_argument("--distance-reweighting",action='store_true',help="Option to add job to DAG to reweight posterior samples due to different distance prior (LVK prod prior)")
parser.add_argument("--extra-args-helper",action=None, help="Filename with arguments for the helper. Use to provide alternative channel names and other advanced configuration (--channel-name, data type)!")
parser.add_argument("--manual-postfix",default='',type=str)
parser.add_argument("--gracedb-id",default=None,type=str)
parser.add_argument("--gracedb-exe",default="gracedb")
parser.add_argument("--use-legacy-gracedb",action='store_true')
parser.add_argument("--internal-use-gracedb-bayestar",action='store_true',help="Retrieve BS skymap from gracedb (bayestar.fits), and use it internally in integration with --use-skymap bayestar.fits.")
parser.add_argument("--event-time",default=None,type=float,help="Event time. Intended to override use of GracedbID. MUST provide --manual-initial-grid ")
parser.add_argument("--calibration",default="C00",type=str)
parser.add_argument("--playground-data",action='store_true', help="Passed through to helper_LDG_events, and changes name prefix")
parser.add_argument("--approx",default=None,type=str,help="Approximant. REQUIRED")
parser.add_argument("--use-gwsurrogate",action='store_true',help="Attempt to use gwsurrogate instead of lalsuite.")
parser.add_argument("--use-gwsignal",action='store_true',help="Attempt to use gwsignal interface.")
parser.add_argument("--l-max",default=2,type=int)
parser.add_argument("--no-matter",action='store_true', help="Force analysis without matter. Really only matters for BNS")
parser.add_argument("--assume-nospin",action='store_true', help="Force analysis with zero spin")
parser.add_argument("--assume-precessing",action='store_true', help="Force analysis *with* transverse spins")
parser.add_argument("--assume-nonprecessing",action='store_true', help="Force analysis *without* transverse spins")
parser.add_argument("--assume-matter",action='store_true', help="Force analysis *with* matter. Really only matters for BNS")
parser.add_argument("--assume-matter-eos",default=None,type=str, help="Force analysis *with* matter. Really only matters for BNS")
parser.add_argument("--assume-matter-conservatively",action='store_true',help="If present, the code will use the full prior range for exploration and sampling. [Without this option, the initial grid is limited to a physically plausible range in lambda-i")
parser.add_argument("--assume-matter-but-primary-bh",action='store_true',help="If present, the code will add options necessary to manage tidal arguments for the smaller body ONLY. (Usually pointless)")
parser.add_argument("--internal-tabular-eos-file",type=str,default=None,help="Tabular file of EOS to use.  The default prior will be UNIFORM in this table!")
parser.add_argument("--sample-eccentricity-squared",action='store_true', help="Option for sampling as well as fitting in eccentricity_squared instead of fitting in eccentricity_squared and sampling in eccentricity (also need option --use-eccentricity-squared")
parser.add_argument("--use-eccentricity-squared",action='store_true', help="Allows for fitting and sampling in eccentricity_squared instead of eccentricity")
parser.add_argument("--sample-eccentricity-ln",action='store_true', help="Option for sampling as well as fitting in eccentricity_ln instead of fitting in eccentricity_ln and sampling in eccentricity (also need option --use-eccentricity-ln")
parser.add_argument("--use-eccentricity-ln",action='store_true', help="Allows for fitting and sampling in eccentricity_ln instead of eccentricity")
parser.add_argument("--assume-eccentric",action='store_true', help="Add eccentric options for each part of analysis")
parser.add_argument("--use-meanPerAno",action='store_true', help="Add meanPerAno options for each part of analysis")
parser.add_argument("--internal-cip-use-periodic-ecc-vars",action='store_true', help="use e cos ell, e sin ell as fitting variables ")
from RIFT.misc import eccentric_phase_pipeline, eccentric_phase_models
eccentric_phase_pipeline.add_arguments(parser)
parser.add_argument("--assume-lowlatency-tradeoffs",action='store_true', help="Force analysis with various low-latency tradeoffs (e.g., drop spin 2, use aligned, etc)")
parser.add_argument("--assume-highq",action='store_true', help="Force analysis with the high-q strategy, neglecting spin2. Passed to 'helper'")
parser.add_argument("--assume-well-placed",action='store_true',help="If present, the code will adopt a strategy that assumes the initial grid is very well placed, and will minimize the number of early iterations performed. Not as extrme as --propose-flat-strategy")
parser.add_argument("--ile-distance-prior",default=None,help="If present, passed through to the distance prior option.   If provided, BLOCKS distance marginalization")
parser.add_argument("--internal-ile-buffer-after-trigger",default=2,type=float,help="Provided to allow user to change time after trigger. NOT FULLY IMPLEMENTED")
parser.add_argument("--internal-ile-request-disk",help="Use if you are transferring large files, or if you otherwise expect a lot of data ")
parser.add_argument("--internal-cip-request-disk",help="Use if you are transferring large files, or if you otherwise expect a lot of data ")
parser.add_argument("--internal-general-request-disk",help="Use if you are transferring large files, or if you otherwise expect a lot of data. Specifically for things like calmarg/surrogate h5 files ")
parser.add_argument("--internal-ile-request-memory",default=4096,type=int,help="ILE memory request in Mb. Only experts should change this.")
parser.add_argument("--internal-ile-n-max",default=None,type=int,help="Set maximum number of evaluations each ILE worker uses. EXPERTS ONLY")
parser.add_argument("--internal-ile-inv-spec-trunc-time",default=None,type=float,help="Timescale of inverse spectrum truncation time. Default in pipeline is zero. Should be no more than 1/2 the segment length")
parser.add_argument("--internal-ile-data-tukey-window-time",default=None,type=float,help="Timescale of the tukey window (total, both sides)")
parser.add_argument("--internal-ile-psd-common-window",action='store_true',help="Default is to use the window shape correction on the input PSD (assumed to be scaled), and NOT to try to scale PSD.  Adding this option means we assume the PSD is not being window-corrected on input, so does not need rescaling. ")
parser.add_argument("--internal-marginalize-distance",action='store_true',help="If present, the code will marginalize over the distance variable. Passed diretly to helper script. Default will be to generate d_marg script *on the fly*")
parser.add_argument("--internal-marginalize-distance-file",help="Filename for marginalization file.  You MUST make sure the max distance is set correctly")
parser.add_argument("--internal-distance-max",type=float,help="If present, the code will use this as the upper limit on distance (overriding the distance maximum in the ini file, or any other setting). *required* to use internal-marginalize-distance in most circumstances")
parser.add_argument("--internal-ile-check-good-enough",action='store_true', help=" IN PROGRESS: force creation of 'ile_good_enough' files in all ILE run directories, and adding to transfer_file_list")
parser.add_argument("--internal-correlate-default",action='store_true',help='Force joint sampling in mc,delta_mc, s1z and possibly s2z')
parser.add_argument("--internal-force-iterations",type=int,default=None,help="If inteeger provided, overrides internal guidance on number of iterations, attempts to force prolonged run. By default puts convergence tests on")
parser.add_argument("--internal-test-convergence-threshold",type=float,default=None,help="The value of the threshold. 0.02 has been default. If not specified, left out of helper command line (where default is maintained) ")
parser.add_argument("--internal-flat-strategy",action='store_true',help="Use the same CIP options for every iteration, with convergence tests on.  Passes --test-convergence, ")
parser.add_argument("--internal-use-amr",action='store_true',help="Changes refinement strategy (and initial grid) to use. PRESENTLY WE CAN'T MIX AND MATCH AMR, CIP ITERATIONS, so this is fixed for the whole run right now; use continuation and 'fetch' to augment")
parser.add_argument("--internal-use-amr-bank",default="",type=str,help="Bank used for template")
parser.add_argument("--internal-use-amr-puff",action='store_true',help="Use puffball with AMR (as usual).  May help with stalling")
parser.add_argument("--internal-use-force-away",type=float,default=None,help="Specific force-away value")
parser.add_argument("--rf-transverse-spin-coordinates", choices=["off","auto","physics3","geometric4","geometric4-phase-excess"], default=None, help="Pass opt-in geometric4 RF fitting basis to every applicable full precessing stage; auto selects geometric4. physics3 is retired and refused")
parser.add_argument("--internal-use-aligned-phase-coordinates", action='store_true', help="If present, instead of using mc...chi-eff coordinates for aligned spin, will use SM's phase-based coordinates. Requires spin for now")
parser.add_argument("--internal-use-rescaled-transverse-spin-coordinates",action='store_true',help="If present, use coordinates which rescale the unit sphere with special transverse sampling")
parser.add_argument("--external-fetch-native-from",type=str,help="Directory name of run where grids will be retrieved.  Recommend this is for an ACTIVE run, or otherwise producing a large grid so the retrieved grid changes/isn't fixed")
parser.add_argument("--internal-propose-converge-last-stage",action='store_true',help="Pass through to helper")
parser.add_argument("--internal-n-iterations-subdag-max",default=10,type=int,help="Subdag convergence proposal max iterations option")
parser.add_argument("--internal-n-evaluations-per-iteration",default=None,type=int,help="Number of ILE evaluation points per iteration, if not set then pipeline selects experience-based default.  Each ILE worker will do a fraction of this total workload.")
parser.add_argument("--add-extrinsic",action='store_true')
parser.add_argument("--add-extrinsic-time-resampling",action='store_true',help="adds the time resampling option.  Only deployed for vectorized calculations (which should be all that end-users can access)")
parser.add_argument("--internal-ile-interpolate-time",action='store_true',help="Pass --interpolate-time True to ILE, enabling cubic interpolation of Q_lm at fractional detector arrival times in the maintained NoLoop likelihood.")
parser.add_argument("--internal-ile-q-time-pregrid-factor",default=None,type=int,choices=list(Q_TIME_PREGRID_CHOICES),help="Opt-in Q-only Fourier pregrid factor: %s. Keeps strain, waveform generation and geocentric time-integration rates unchanged. Forwarded through the helper as --q-time-pregrid-factor. Values above 1 require ordinary vectorized NoLoop and cubic interpolation; unsupported rotation/frequency-response/calibration paths or a conflicting explicit stencil are refused at workflow build time. Default None emits nothing. INI non-boolean values override CLI, so do not specify conflicting values in both." % ("|".join(str(c) for c in Q_TIME_PREGRID_CHOICES),))
parser.add_argument("--internal-ile-srate-time-resampling",default=None, help=" Adds --srate-resample-time-marginalization to ILE for  output, to provide higher-resolution time output ")
parser.add_argument("--internal-ile-srate-internal",default=None, help=" Adds --srate-internal to ILE, modifying how calculations are performed internally to use a higher sampling rate ")
parser.add_argument("--batch-extrinsic",action='store_true')
parser.add_argument("--fmin",default=20,type=int,help="Mininum frequency for integration. template minimum frequency (we hope) so all modes resolved at this frequency")  # should be 23 for the BNS
parser.add_argument("--fmin-template",default=None,type=float,help="Mininum frequency for template. If provided, then overrides automated settings for fmin-template = fmin/Lmax")  # should be 23 for the BNS
parser.add_argument("--data-LI-seglen",default=None,type=int,help="If specified, passed to the helper. Uses data selection appropriate to LI. Must specify the specific LI seglen used.")
parser.add_argument("--choose-data-LI-seglen",action='store_true')
parser.add_argument("--fix-bns-sky",action='store_true')
parser.add_argument("--declination",default=0.1,type=float)
parser.add_argument("--right-ascension",default=0.57,type=float)
parser.add_argument("--ile-sample-psi-j", action="store_true",
    help="Adapt polarization relative to projected J in every batchmode ILE stage, including "
         "ILE_extr. Requires L-frame modes, sampled orbital phase and uniform polarization. "
         "Selects AV unless a conflicting sampler was specified. Outputs retain physical L-frame psi.")
parser.add_argument("--ile-sampler-method",type=str,default=None)
parser.add_argument("--ile-n-eff",type=int,default=None,help="ILE n_eff passed to helper/downstream. Default internally is 50; lower is faster but less accurate, going much below 10 could be dangerous ")
parser.add_argument("--cip-sampler-method",type=str,default=None)
parser.add_argument("--cip-sampler-portfolio-list",type=str,default=None,help="if sampler-method==portfolio, string-separated list of options. Goes into --sampler-portfolio array in CIP argument list ")
parser.add_argument("--cip-sampler-oracle-list",type=str,default=None,help="if sampler-method==portfolio, string-separated list of options from [RS,Climb]. Goes into --sampller-oracle array in CIP argument list. Note if you have supplementary arguments like --sampler-oracle-args, -oracle-reference-sample-file, --oracle-reference-sample-params, you need to pass these with manual-extra-cip-args ")
parser.add_argument("--cip-fit-method",type=str,default=None)
parser.add_argument("--cip-internal-use-eta-in-sampler",action='store_true', help="Use 'eta' as a sampling parameter. Designed to make GMM sampling behave particularly nicely for objects which could be equal mass")
parser.add_argument("--ile-jobs-per-worker",type=int,default=None,help="Default will be 20 per worker usually for moderate-speed approximants, and more for very fast configurations")
parser.add_argument("--ile-no-gpu",action='store_true')
parser.add_argument("--ile-xpu",action='store_true',help='Request ILE run on both GPU and CPU. Disables ile_force_gpu, if provided!')
parser.add_argument("--ile-force-gpu",action='store_true')
parser.add_argument("--ile-gpu-fanout",default=None,help="Multi-GPU ILE fan-out: split each ILE batch's intrinsic-grid range across N GPUs on the node (one shard per GPU).  Integer N (also requests N GPUs+CPUs) or 'auto' (split across whatever GPUs are visible at runtime).  Baked into the generated ile_pre.sh, so it needs no runtime environment.  Equivalent to setting RIFT_ILE_GPU_FANOUT.  Requires --ile-force-gpu.")
parser.add_argument("--fake-data-cache",type=str)
parser.add_argument("--spin-magnitude-prior",default='default',type=str,help="options are default [uniform mag for precessing, zprior for aligned], volumetric, uniform_mag_prec, uniform_mag_aligned, zprior_aligned")
parser.add_argument("--eccentricity-prior",default='uniform',type=str,help="Target prior for convergence subdags and the final CIP group: uniform in e ('uniform') or uniform in log(e) ('log_uniform'). Preliminary eccentric PE groups use uniform.")
parser.add_argument("--force-lambda-max",default=None,type=float,help="Provide this value to override the value of lambda-max provided") 
parser.add_argument("--force-lambda-small-max",default=None,type=float,help="Provide this value to override the value of lambda-small-max provided") 
parser.add_argument("--force-lambda-no-linear-init",action='store_true',help="Disables use of priors focused towards small lambda for initial iterations. Designed for PP plot tests with wide/uniform priors.")
parser.add_argument("--force-chi-max",default=None,type=float,help="Provide this value to override the value of chi-max provided") 
parser.add_argument("--force-chi-small-max",default=None,type=float,help="Provide this value to override the value of chi-max provided") 
parser.add_argument("--force-ecc-max",default=None,type=float,help="Provide this value to override the value of ecc-max provided")
parser.add_argument("--force-ecc-min",default=None,type=float,help="Provide this value to override the value of ecc-min provided")
parser.add_argument("--force-comp-max",default=1000,type=float,help="Provide this value to override the value of the max component mass in CIP provided")
parser.add_argument("--force-comp-min",default=1,type=float,help="Provide this value to override the value of min component mass in CIP provided")
parser.add_argument("--force-meanPerAno-max",default=None,type=float,help="Provide this value to override the value of meanPerAno-max provided")
parser.add_argument("--force-meanPerAno-min",default=None,type=float,help="Provide this value to override the value of meanPerAno-min provided")
parser.add_argument("--scale-mc-range",type=float,default=None,help="If using the auto-selected mc, scale the ms range proposed by a constant factor. Recommend > 1. . ini file assignment will override this.")
parser.add_argument("--limit-mc-range",default=None,type=str,help="Pass this argumen through to the helper to set the mc range")
parser.add_argument("--force-mc-range",default=None,type=str,help="Pass this argumen through to the helper to set the mc range")
parser.add_argument("--force-eta-range",default=None,type=str,help="Pass this argumen through to the helper to set the eta range")
parser.add_argument("--allow-subsolar", action='store_true', help="Override limits which otherwise prevent subsolar mass PE")
parser.add_argument("--force-hint-snr",default=None,type=str,help="Pass this argumen through to the helper to control source amplitude effects")
parser.add_argument("--force-initial-grid-size",default=None,type=float,help="Only used for automated grids.  Passes --force-initial-grid-size down to helper")
parser.add_argument("--hierarchical-merger-prior-1g",action='store_true',help="As in 1903.06742")
parser.add_argument("--hierarchical-merger-prior-2g",action='store_true',help="As in 1903.06742")
parser.add_argument("--link-reference-pe",action='store_true',help="If present, creates a directory 'reference_pe' and adds symbolic links to fiducial samples. These can be used by the automated plotting code.  Requires LVC_PE_SAMPLES environment variable defined!")
parser.add_argument("--link-reference-psds",action='store_true',help="If present, uses the varialbe LVC_PE_CONFIG to find a 'reference_pe_config_map.dat' file, which provides the location for reference PSDs.  Will override PSDs used / setup by default")
parser.add_argument("--make-bw-psds",action='store_true',help='If present, adds nodes to create BW PSDs to the dag.  If at all possible, avoid this and re-use existing PSDs')
parser.add_argument("--link-bw-psds",action='store_true',help='If present, uses the script retrieve_bw_psd_for_event.sh  to find a precomputed BW psd, and convert it to our format')
parser.add_argument("--use-online-psd",action='store_true', help="If present, will use the online PSD estimates")
parser.add_argument("--ile-copies",default=1,type=int)
parser.add_argument("--ile-retries",default=3,type=int)
parser.add_argument("--general-retries",default=3,type=int)
parser.add_argument("--ile-runtime-max-minutes",default=None,type=int,help="If not none, kills ILE jobs that take longer than the specified integer number of minutes. Do not use unless an expert")
parser.add_argument("--fit-save-gp",action="store_true",help="If true, pass this argument to CIP. GP plot for each iteration will be saved. Useful for followup investigations or reweighting. Warning: lots of disk space (1G or so per iteration)")
parser.add_argument("--cip-explode-jobs",type=int,default=None)
parser.add_argument("--cip-explode-jobs-last",type=int,default=None,help="Number of jobs to use in last stage.  Hopefully in future auto-set")
parser.add_argument("--cip-explode-jobs-auto",action='store_true',help="Auto-select --cip-explode-jobs based on SNR. Changes both cip-explode-jobs and cip-explode-jobs-last")
parser.add_argument("--cip-explode-jobs-auto-scale",type=float,default=None,help="Scales up number of jobs requested by cip-explode-jobs-auto")
parser.add_argument("--cip-explode-jobs-dag",type=float,default=None,help="Uses subdag for CIP, with many retries - adaptively will terminate at target work level")
parser.add_argument("--cip-quadratic-first",action='store_true')
parser.add_argument("--cip-sigma-cut",default=None,type=float,help="sigma-cut is an error threshold for CIP.  Passthrough")
parser.add_argument("--n-output-samples",type=int,default=5000,help="Number of output samples generated in the interim iteration")
parser.add_argument("--n-output-samples-last",type=int,default=20000,help="Number of output samples generated in the final iteration")
parser.add_argument("--internal-last-iteration-extrinsic-samples-per-ile",default=5,type=int,help="Draw this many samples from each ILE job")
parser.add_argument("--internal-last-iteration-extrinsic-samples-per-ile-internal",default=10,type=int,help="Draw this many samples from each ILE job")
parser.add_argument("--internal-cip-cap-neff",type=int,default=500,help="Largest value for CIP n_eff to use for *non-final* iterations. ALWAYS APPLIED. ")
parser.add_argument("--internal-cip-neff-internal",type=int,default=None,help="If set, the per-worker CIP --n-eff for every iteration group except the last. Replaces the default, which is min(n_output_samples/cip_explode_jobs, internal_cip_cap_neff/cip_explode_jobs + 1). Default unset (no change).")
parser.add_argument("--internal-cip-neff-internal-last",type=int,default=None,help="If set, the per-worker CIP --n-eff for the last iteration group. Without --add-extrinsic it replaces n_output_samples/cip_explode_jobs_last in the CIP line. With --add-extrinsic the builder sets the final workers' --n-eff to n_output_samples_last/cip_explode_jobs_last, so this is also passed to the builder as --cip-n-eff-last and replaces that. Default unset (no change).")
parser.add_argument("--internal-cip-neff-lower-bound",type=int,default=None,help="If set, a floor on the per-worker CIP --n-eff for every iteration group, applied after the defaults and --internal-cip-neff-internal[-last]. Use when many CIP workers drive internal_cip_cap_neff/cip_explode_jobs too low. Also passed to the builder as --cip-n-eff-last-lower-bound, so it reaches the final workers with --add-extrinsic. Default unset (no change).")
parser.add_argument('--internal-cip-tripwire',type=float,help="Passed to CIP")
parser.add_argument("--internal-cip-temper-log",action='store_true',help="Use temper_log in CIP.  Helps stabilize adaptation for high q for example")
parser.add_argument("--internal-cip-request-memory",default=None,type=int,help="ILE memory request in Mb. Only experts should change this.")
parser.add_argument("--internal-ile-sky-network-coordinates",action='store_true',help="Passthrough to ILE ")
parser.add_argument("--internal-ile-sky-network-coordinates-raw",action='store_true',help="Passthrough to ILE ")
parser.add_argument("--internal-ile-rotate-phase", action='store_true')
parser.add_argument("--internal-loud-signal-mitigation-suite",action='store_true',help="Enable more aggressive adaptation - make sure we adapt in distance, sky location, etc rather than use uniform sampling, because we are constraining normally subdominant parameters")
parser.add_argument("--internal-ile-freezeadapt",action='store_true',help="Passthrough to ILE ")
parser.add_argument("--internal-ile-reset-adapt",action='store_true',help="Force reset of adaptation")
parser.add_argument("--internal-ile-force-noreset-adapt",action='store_true',help="Undo any attempt to --force-reset-all")
parser.add_argument("--internal-ile-adapt-log",action='store_true',help="Passthrough to ILE ")
parser.add_argument("--internal-ile-auto-logarithm-offset",action='store_true',help="Passthrough to ILE")
parser.add_argument("--internal-ile-use-lnL",action='store_true',help="Passthrough to ILE via helper.  Will DISABLE auto-logarithm-offset and manual-logarithm-offset for ILE")
parser.add_argument("--ile-additional-files-to-transfer",default=None,help="Comma-separated list of filenames. To append to the transfer file list for ILE jobs (only). Intended for surrogates in LAL_DATA_PATH for wide-ranging use")
parser.add_argument("--internal-cip-use-lnL",action='store_true')
parser.add_argument("--manual-initial-grid",default=None,type=str,help="Filename (full path) to initial grid. Copied into proposed-grid.xml.gz, overwriting any grid assignment done here")
parser.add_argument("--manual-initial-grid-supplements",action='store_true', help="Manual inital grid used to SUPPLEMENT output of the default helper grid.")
parser.add_argument("--manual-extra-ile-args",default=None,type=str,help="Avenue to adjoin extra ILE arguments.  Needed for unusual configurations (e.g., if channel names are not being selected, etc)")
parser.add_argument("--internal-ile-force-adapt-all",action='store_true', help="Syntactic sugar to prevent need to add manual-extra-ile-args for this: easier on user")
parser.add_argument("--puff-periodic-mode", choices=["off", "gap", "mean"], default="off", help="Unwrap every native periodic puff coordinate before covariance estimation. gap cuts at the largest empty arc; mean cuts opposite the circular mean. Opt-in pending campaign backtests; effective eccentric phase retains its own chart.")
parser.add_argument("--internal-puff-transverse",action='store_true', help=" appends the following arguments: --parameter phi1 --parameter phi2 --parameter chi1_perp_u --parameter chi2_perp_u ")
parser.add_argument("--internal-puff-mu-random-transverse", action='store_true',
                    help="Opt-in BBH/BasicIteration: use mu1,mu2,q,s2z puff plus RANDOM transverse spins for the first CIP batch; later batches (including refinement subdags) use internal-puff-transverse covariance puff. Default: unchanged legacy puff.")
parser.add_argument("--manual-extra-puff-args",default=None,type=str,help="Avenue to adjoin extra PUFF arguments.  ")
parser.add_argument("--manual-extra-test-args",default=None,type=str,help="Avenue to adjoin extra TEST arguments.  ")
parser.add_argument("--manual-extra-cip-args",default=None,type=str,help="Avenue to adjoin extra CIP arguments.  Needed for external priors or likelihoods in CIP stage")
parser.add_argument("--verbose",action='store_true')
parser.add_argument("--use-downscale-early",action='store_true', help="If provided, the first block of iterations are performed with lnL-downscale-factor passed to CIP, such that rho*2/2 * lnL-downscale-factor ~ (15)**2/2, if rho_hint > 15 ")
parser.add_argument("--use-gauss-early",action='store_true',help="If provided, use gaussian resampling in early iterations ('G'). Note this is a different CIP instance than using a quadratic likelihood!")
parser.add_argument("--use-quadratic-early",action='store_true',help="If provided, use a quadratic fit in the early iterations'")
parser.add_argument("--use-gp-early",action='store_true',help="If provided, use a gp fit in the early iterations'")
parser.add_argument("--use-cov-early",action='store_true',help="If provided, use cov fit in the early iterations'")
parser.add_argument("--use-osg",action='store_true',help="Restructuring for ILE on OSG. The code by default will use CVMFS")
parser.add_argument("--use-osg-cip",action='store_true',help="Restructuring for ILE on OSG. The code by default will use CVMFS")
parser.add_argument("--use-osg-file-transfer",action='store_true',help="Restructuring for ILE on OSG. The code will NOT use CVMFS, and instead will try to transfer the frame files.")
parser.add_argument("--internal-use-oauth-files",default=None,type=str,help="Option for low level pipeline writer to use scitokens. Useful if files on osdf need to be transferred, like containers ")
parser.add_argument("--internal-truncate-files-for-osg-file-transfer",action='store_true',help="If use-osg-file-transfer, will use FrCopy plus the start/end time to build the frame directory.")
parser.add_argument("--condor-local-nonworker",action='store_true',help="Provide this option if job will run in non-NFS space. ")
parser.add_argument("--condor-local-nonworker-igwn-prefix",action='store_true', help="Adds some prefix text to start up cvmfs igwn environment, so local jobs have access to standard RIFT operators. Required for public OSG.")
parser.add_argument("--condor-nogrid-nonworker",action='store_true',help="NOW STANDARD, auto-set if you pass use-osg   Causes flock_local for 'internal' jobs, UNLESS using --use-osg-public")
parser.add_argument("--use-osg-simple-requirements",action='store_true',help="Provide this option if job should use a more aggressive setting for OSG matching ")
parser.add_argument("--use-osg-public",action='store_true',help="Activate public osg settings. Enforces use-osg, condor-local-nonworker, and condor_local+nonworker_igwn_prefix")
parser.add_argument("--archive-pesummary-label",default=None,help="If provided, creates a 'pesummary' directory and fills it with this run's final output at the end of the run")
parser.add_argument("--archive-pesummary-event-label",default="this_event",help="Label to use on the pesummary page itself")
parser.add_argument("--internal-mitigate-fd-J-frame",default="L_frame",help="L_frame|rotate, choose method to deal with ChooseFDWaveform being in wrong frame. Default is to request L frame for inputs")
opts=  parser.parse_args()

# Multi-GPU ILE fan-out: --ile-gpu-fanout funnels through RIFT_ILE_GPU_FANOUT, which
# create_event_parameter_pipeline_BasicIteration (run via os.system, inheriting this
# environment) and dag_utils read at DAG-build time to size request_GPUs/CPUs and bake
# the value into ile_pre.sh.  A CLI value wins over any inherited environment value.
if opts.ile_gpu_fanout is not None:
    os.environ['RIFT_ILE_GPU_FANOUT'] = str(opts.ile_gpu_fanout)

config_stored=None; config_dict=None
ile_condor_commands = None
if (opts.use_ini):
    # Attempt to lazy-parse all command line arguments from ini file
    config = ConfigParser.ConfigParser()
    config.optionxform=str # force preserve case! Important for --choose-data-LI-seglen
    config.read(opts.use_ini)
    if 'rift-pseudo-pipe' in config:
        # get the list of items
        rift_items = dict(config["rift-pseudo-pipe"])
        config_dict = vars(opts) # access dictionry of options
#        print(config_dict)
#        print(list(rift_items))

        # acounting groups/users: if presnet and NOT DEFINED IN ENV (which dominates!), define them
        if not('LIGO_USER_NAME'  in os.environ) and 'accounting_group_user' in rift_items:
            os.environ["LIGO_USER_NAME"] = rift_items['accounting_group_user']
        if not('LIGO_ACCOUNTING'  in os.environ) and 'accounting_group' in rift_items:
            os.environ["LIGO_ACCOUNTING"] = rift_items['accounting_group']

        if not('RIFT_REQUIRE_GPUS' in os.environ) and 'ile_require_gpus' in rift_items:
            os.environ['RIFT_REQUIRE_GPUS'] = rift_items['ile_require_gpus']

        if 'SINGULARITY_RIFT_IMAGE' not in os.environ and 'singularity_rift_image' in rift_items:
            os.environ['SINGULARITY_RIFT_IMAGE'] = rift_items['singularity_rift_image']
        if 'SINGULARITY_BASE_EXE_DIR' not in os.environ and 'singularity_base_exe_dir' in rift_items:
            os.environ['SINGULARITY_BASE_EXE_DIR'] = rift_items['singularity_base_exe_dir']
        
        # attempt to lazy-select the command-line that are present in the ini file section
        for item in rift_items:
            item_renamed = item.replace('-','_')
            if item_renamed == "ile_sample_psi_j" and opts.ile_sample_psi_j:
                continue  # An explicit CLI request takes precedence over an ini default.
            if (item_renamed in config_dict):
                val = rift_items[item].strip()
#                if not(config_dict[item_renamed]):   # needs to be set to some value. Don't *disable* what is enabled on command line
                print(" ini file parser (overrides command line, except booleans): ",item, rift_items[item])
                if val != "":
                    if 'manual_extra' in item_renamed: # manual-extra-ile-args, manual-extra-cip-args, etc. Do not parse, pass through!
                        config_dict[item_renamed] = val
                    else:
                        config_dict[item_renamed] = eval(rift_items[item])
                else:
                    config_dict[item_renamed] = True
        print(config_dict)
    # Condor commands for ile
    if 'rift-ile-condor' in config:
        rift_items = dict(config["rift-ile-condor"])
        config_ile_condor_dict = vars(opts) # access dictionry of options
        ile_condor_commands = []
        for item in rift_items:
            val = rift_items[item].strip()
            ile_condor_commands.append([item, val])

# Some ini files quote the entire manual argument list. Unwrap that list
# before checking or emitting its individual flags. Keep quoted values intact.
if (isinstance(opts.manual_extra_ile_args, str) and opts.manual_extra_ile_args.lstrip().startswith(('"', "'"))
        and (opts.ile_sample_psi_j or opts.fix_bns_sky or "--declination" in opts.manual_extra_ile_args
             or "--right-ascension" in opts.manual_extra_ile_args)):
    _manual = shlex.split(opts.manual_extra_ile_args)
    if len(_manual) == 1 and _manual[0].lstrip().startswith("--"):
        opts.manual_extra_ile_args = _manual[0]

# Resolve after the ini so the workers use a consistent sampler.
if opts.ile_sample_psi_j:
    _psi_j_ile_flags(opts.manual_extra_ile_args or "", parser)
    if opts.ile_sampler_method not in (None, "AV"):
        parser.error("--ile-sample-psi-j requires --ile-sampler-method AV (check [rift-pseudo-pipe])")
    opts.ile_sampler_method = "AV"
    if opts.internal_mitigate_fd_J_frame != "L_frame":
        parser.error("--ile-sample-psi-j requires L-frame modes")
    if opts.internal_ile_rotate_phase:
        parser.error("--ile-sample-psi-j conflicts with --internal-ile-rotate-phase")

# The INI can override non-boolean CLI values, so validate the resolved request.
if opts.internal_ile_q_time_pregrid_factor is not None:
    validate_q_time_pregrid_factor(opts.internal_ile_q_time_pregrid_factor)
    refuse_unhonourable_q_time_pregrid(
        opts.internal_ile_q_time_pregrid_factor,
        "--time-marginalization --vectorized --gpu " + (opts.manual_extra_ile_args or ""),
        "pipeline options before invoking the helper")

if opts.calibration_reweighting_adaptive:
    if (not opts.calibration_reweighting or not opts.add_extrinsic
            or not opts.add_extrinsic_time_resampling
            or not (opts.bilby_pickle_file or opts.bilby_ini_file)):
        parser.error("--calibration-reweighting-adaptive requires --calibration-reweighting, "
                     "--add-extrinsic --add-extrinsic-time-resampling and a Bilby pickle or ini.")
    if opts.use_subdags or opts.internal_use_amr:
        parser.error("Adaptive calibration reweighting requires BasicIteration on rift_O4c.")
    opts.calibration_reweighting_initial_extra_args = opts.calibration_reweighting_initial_extra_args or ""
    if opts.calibration_reweighting_osg and not opts.calibration_reweighting_batchsize:
        parser.error("Adaptive OSG calibration requires batched reweighting for output transfer.")
    if (opts.calibration_reweighting_batchsize is not None
            and opts.calibration_reweighting_batchsize < 1):
        parser.error("Adaptive calibration requires a positive calibration batch size.")
    if opts.calibration_reweighting_count is not None and opts.calibration_reweighting_count < 1:
        parser.error("Adaptive calibration requires a positive evaluation curve count.")
    if opts.bilby_pickle_file:
        opts.bilby_pickle_file = os.path.abspath(os.path.expanduser(opts.bilby_pickle_file))
        if opts.calibration_reweighting_osg:
            directory = opts.calibration_reweighting_envelope_directory
            if not directory or not os.path.isdir(os.path.expanduser(directory)):
                parser.error("Adaptive OSG calibration with a Bilby pickle requires "
                             "--calibration-reweighting-envelope-directory containing IFO.txt envelopes.")
            opts.calibration_reweighting_envelope_directory = os.path.abspath(
                os.path.expanduser(directory))
    elif opts.bilby_ini_file:
        opts.bilby_ini_file = os.path.abspath(os.path.expanduser(opts.bilby_ini_file))
    if opts.calibration_reweighting_batchsize:
        opts.calibration_reweighting_extra_args = (
            f"{opts.calibration_reweighting_extra_args or ''} --adaptive-calibration "
            f"--adaptive-expected-count {int(opts.n_output_samples_last)}").strip()

if opts.puff_periodic_mode not in ('off', 'gap', 'mean'):
    parser.error('--puff-periodic-mode must be off, gap, or mean')
if opts.puff_periodic_mode != 'off' and opts.internal_use_amr:
    parser.error('--puff-periodic-mode requires the covariance puff workflow, not AMR')


# After the ini, which can set the mode.
if eccentric_phase_pipeline.requested(opts):
    if not opts.assume_eccentric or not opts.use_meanPerAno:
        parser.error('--eccentric-phase-coordinates requires --assume-eccentric and --use-meanPerAno')
    if opts.internal_cip_use_periodic_ecc_vars or opts.internal_use_amr:
        parser.error('Effective eccentric-phase coordinates cannot be combined with the legacy periodic-ecc basis or AMR')
    eccentric_phase_pipeline.validate_request(opts)

if opts.rf_transverse_spin_coordinates == 'physics3':
    from RIFT.misc.rf_transverse_spin import RETIRED_MESSAGE
    parser.error(RETIRED_MESSAGE)


if opts.use_osg:
    opts.condor_nogrid_nonworker = True  # note we ALSO have to check this if we set use_osg in the ini file! Moved statement so flagged

if opts.use_osg_public:
    opts.use_osg=True
    opts.condor_local_nonworker=True
    opts.condor_local_nonworker_igwn_prefix=False
    opts.condor_nogrid_nonworker=False

if opts.ledger_run_pilots < 1 or (opts.ledger_run_pilots > 1 and not opts.ledger_run):
    parser.error("--ledger-run-pilots must be >= 1 and requires --ledger-run")
if opts.ledger_run:
    if opts.ile_sampler_method != "AV":
        parser.error("--ledger-run on rift_O4c requires --ile-sampler-method AV")
    _ledger_bad = [
        name for flag, name in (
            (opts.use_subdags, "--use-subdags"),
            (opts.use_ile_subdags, "--use-ile-subdags"),
            (opts.internal_use_amr, "--internal-use-amr"),
            (opts.calibration_reweighting, "--calibration-reweighting"),
            (opts.distance_reweighting, "--distance-reweighting"),
            (bool(opts.archive_pesummary_label), "--archive-pesummary-label"),
            (opts.internal_ile_check_good_enough, "--internal-ile-check-good-enough"),
        ) if flag
    ]
    if _ledger_bad:
        parser.error("--ledger-run is incompatible with: " + ", ".join(_ledger_bad))
    from RIFT.ledger import rundir as _ledger_rundir_check
    try:
        _ledger_tr, _ledger_ex = _ledger_rundir_check.resolve_ledger_run_args(
            opts.ledger_run_args, add_extrinsic=bool(opts.add_extrinsic),
            use_osg=bool(opts.use_osg), pilots=int(opts.ledger_run_pilots))
    except SystemExit as _exc:
        parser.error(str(_exc))
    _ledger_rb = dict(_ledger_rundir_check._options(_ledger_ex)).get("--resident-backend", [])
    if opts.ile_no_gpu and (opts.use_osg or opts.add_extrinsic or any(v.startswith("cupy") for v in _ledger_rb)):
        parser.error("--ledger-run with --use-osg, --add-extrinsic, or cupy-noloop-2dsky requires GPUs (cannot combine with --ile-no-gpu)")

if opts.ile_copies <=0:
    raise Exception(" Must have 1 or more ILE instances per intrinsic point")

if not(opts.internal_mitigate_fd_J_frame in ['L_frame', 'rotate']):
    raise Exception(" Unknown option for internal_mitigate_fd_J_frame")
if (opts.approx in ['IMRPhenomXPHM' or 'IMRPhenomXO4']) and opts.assume_precessing:
    print(" NOTE NOTE NOTE : Mitigation of ChooseFDWaveform frame being applied : {} ".format(opts.internal_mitigate_fd_J_frame))

if opts.internal_loud_signal_mitigation_suite:
    opts.internal_ile_freezeadapt=False  # make sure to adapt every iteration, and adapt in distance if present
    if opts.ile_sampler_method == 'adaptive_cartesian_gpu' or opts.ile_sampler_method == 'GMM':
        opts.internal_ile_use_lnL = True
        # For coordinate-tied systems, some special options
        opts.internal_ile_sky_network_coordinates=True # skymap is better
        opts.internal_ile_rotate_phase = True  # phase coordinates can be sharper

# Default prior for aligned analysis should be z prior !
if opts.assume_nonprecessing or opts.approx == "IMRPhenomD":
    prior_args_lookup["default"] = prior_args_lookup["zprior_aligned"]
    opts.internal_puff_transverse=False


if opts.ile_xpu:
    opts.ile_force_gpu = False

if not(opts.ile_jobs_per_worker):
    opts.ile_jobs_per_worker=20
    if opts.assume_nospin or opts.assume_nonprecessing or (opts.approx == "IMRPhenomD" or opts.approx == "SEOBNRv4"):
        if opts.internal_marginalize_distance:
            # if we are using distance marginalization, use many more jobs per worker, to reduce startup transient relative cost (and queuing time latency). Jobs are too fast.
            opts.ile_jobs_per_worker =100 

if opts.use_production_defaults:
    opts.condor_nogrid_nonworker =True
    opts.use_cov_early =True
    opts.internal_marginalize_distance =True
    opts.cip_explode_jobs = 5 # will be overriden later
    if opts.use_osg:
        opts.use_nogrid_nonworker = True
        opts.ile_retries=10  # very unstable environment

if opts.internal_use_amr:
    # Require subdags!  Makes sure we evaluate all subgrid points
    opts.use_subdags = True
    # Disable incompatible settings
    opts.external_fetch_native_from = None
    opts.cip_explode_jobs= None

    amr_q_coord = "delta"
    amr_q_coord_range="0.0,0.95"
#    amr_q_coord = "eta"
#    amr_q_coord_range="0.05,0.249999"

if opts.internal_force_iterations and opts.internal_propose_converge_last_stage:
    print("==> Inconsistent options --internal-force-iterations and --internal-propose-converge-last-stage, overriding former")
    opts.internal_force_iterations= None # Can't force iteration number if we are using arbitrary iterate to convergence!

download_request = " get file "
gracedb_exe =opts.gracedb_exe
if opts.use_legacy_gracedb:
    gracedb_exe = "gracedb_legacy"
    download_request = " download "


if opts.assume_highq:
    opts.internal_correlate_default=True
event_dict={}
manual_gwsignal = '--use-gwsignal' in shlex.split(opts.manual_extra_ile_args or '')

if (opts.approx is None) and not (opts.use_ini is None):
#    config = ConfigParser.ConfigParser()
#    config.read(opts.use_ini)
    approx_name_ini = config.get('engine', 'approx').strip()
    if approx_name_ini[:1] in ('"', "'") and approx_name_ini[-1:] == approx_name_ini[:1]:
        approx_name_ini = approx_name_ini[1:-1]
    if opts.use_gwsignal or manual_gwsignal:
        opts.approx = approx_name_ini
    else:
        opts.approx = lalsim.GetStringFromApproximant(
            lalsim.SimInspiralGetApproximantFromString(approx_name_ini)
        )
    print( " Approximant provided in ini file: ",opts.approx)
elif opts.approx is None:
    print( " Approximant required! ")
    sys.exit(1)

if opts.use_osg and not(opts.use_osg_file_transfer): 
    print(" datafind: changing LIGO_DATAFIND_SERVER internally to find CVMFS-disseminated data")
    os.environ["LIGO_DATAFIND_SERVER"]="datafind.ligo.org:443"   #  enable lookup of data for public cvmfs

if opts.make_bw_psds:
    if not(opts.choose_data_LI_seglen) and (opts.data_LI_seglen is None):
        print( " To use the BW PSD, you MUST provide a default analysis seglen ")
        sys.exit(1)

if opts.online:
        opts.use_online_psd =True
        if opts.link_bw_psds:
            print( " Inconsistent options for PSDs ")
            sys.exit(1)

fmin = opts.fmin
fmin_template  = opts.fmin
if opts.l_max > 2:
    print( " ==> Reducing minimum template frequency because of HM <== ")
    fmin_template = opts.fmin * 2./opts.l_max
if not(opts.fmin_template is None):
    fmin_template = opts.fmin_template
gwid = opts.gracedb_id if (not opts.gracedb_id is None) else '';
if opts.gracedb_id is None:
    gwid="manual_"+ format_gps_time(opts.event_time)
    if not (opts.use_ini is None):
        gwid = ''
elif opts.use_coinc and opts.fake_data_cache:
    # if gracedb id is NOT none, but if we have a coinc and cache file, do nothing/no warnings
   print("  pseudo_pipe: no authenticated lookup needed, coinc and cache file provided as ", opts.use_coinc, opts.fake_data_cache)     
else:
    from RIFT.misc.dag_utils import which
    # https://computing.docs.ligo.org/guide/htcondor/credentials/#scitokens
    print(" ===> WARNING <=== ")
    print(" gracedb id provided but either missing coinc file or cache file; lookup necessary, possibly requiring authentication ")
    cmd_httoken_info = which('httokendecode')
    if not (cmd_httoken_info):
        print("   - no httokendecode - ")
    else:
        print(" Token info , if any ")
        os.system(cmd_httoken_info)
        # checks X509_USER_PROXY env variable
        # if empty, checks grid-proxy-info -path
        # if empty, fails and tells you to run ligo-proxy-init
    # if not("X509_USER_PROXY" in os.environ.keys()):
    #     cmd_grid = which("ecp-cert-info")  # current default
    #     if not cmd_grid:
    #         cmd_grid = which('grid-proxy-info')  # old behavior
    #     str_proxy =subprocess.check_output([cmd_grid,'-path']).rstrip()
    #     if len(str_proxy) < 1:
    #         print( " Run ligo-proxy-init or otherwise have a method to query gracedb / use CVMFS frames as you need! ! ")
    #         sys.exit(1)
print(" Event ", gwid)
base_dir = os.getcwd()
if opts.use_rundir:
    base_dir =''
#if opts.use_ini:
#    base_dir =''  # all directories are provided as full path names


if opts.choose_data_LI_seglen:
    coinc_file = "coinc.xml"
    if not(opts.use_coinc):
        cmd_event = gracedb_exe + download_request + opts.gracedb_id  + " coinc.xml"
        if not(opts.use_legacy_gracedb):
            cmd_event += " > coinc.xml "
        os.system(cmd_event)
        cmd_fix_ilwdchar = "{}ligolw_no_ilwdchar coinc.xml".format(ligolw_prefix); os.system(cmd_fix_ilwdchar) # sigh, need to make sure we are compatible
    elif opts.use_coinc:
        coinc_file = opts.use_coinc
    event_dict = retrieve_event_from_coinc(coinc_file)
    P=lalsimutils.ChooseWaveformParams()
    P.m1 = event_dict["m1"]*lal.MSUN_SI; P.m2=event_dict["m2"]*lal.MSUN_SI; P.s1z = event_dict["s1z"]; P.s2z = event_dict["s2z"]
    P.fmin = opts.fmin  #  fmin we will use internally
    T_wave = lalsimutils.estimateWaveformDuration(P) +2  # 2 second buffer on end; note that with next power of 2, will go up to 4s
    T_wave_round = lalsimutils.nextPow2( T_wave)

    # For frequency-domain approximants, I need another factor of 2!
    # We have an extra buffer
    if lalsim.SimInspiralImplementedFDApproximants(P.approx)==1:
            print( " FD approximant, needs extra buffer for RIFT at present ")
            T_wave_round *=2 

    print( " Assigning auto-selected segment length ", T_wave_round)
    opts.data_LI_seglen  = T_wave_round

    # Problem with SEOBNRv3 starting frequencies
    mtot_msun = event_dict["m1"]+event_dict["m2"] 
    if ('SEOB' in opts.approx) and mtot_msun > 90*(20./opts.fmin):
            fmin_template = int(14*(90/mtot_msun))   # should also decrease this due to lmax!
            print( "  SEOB starting frequencies need to be reduced for this event; trying ", fmin_template)


is_analysis_precessing =False
is_analysis_eccentric =False
if opts.approx == "SEOBNRv3" or opts.approx == "NRSur7dq2" or opts.approx == "NRSur7dq4" or (opts.approx == 'SEOBNv3_opt') or (opts.approx == 'IMRPhenomPv2') or (opts.approx =="SEOBNRv4P" ) or (opts.approx == "SEOBNRv4PHM") or (opts.approx == "SEOBNRv5PHM") or ('SpinTaylor' in opts.approx) or ('IMRPhenomTP' in opts.approx or ('IMRPhenomXP' in opts.approx)):
        is_analysis_precessing=True
if opts.assume_precessing:
        is_analysis_precessing = True
if opts.assume_nonprecessing:
        is_analysis_precessing = False
if opts.assume_eccentric:
        is_analysis_eccentric = True

if opts.internal_puff_mu_random_transverse:
    if opts.assume_nospin or opts.assume_nonprecessing or not is_analysis_precessing:
        raise ValueError('--internal-puff-mu-random-transverse requires a precessing analysis')
    if any(getattr(opts, name, False) for name in (
            'assume_matter', 'assume_eccentric', 'use_EOB_parameters',
            'internal_use_amr', 'use_subdags')):
        raise ValueError('early mu/random-transverse puff currently supports precessing BBH with BasicIteration')
    opts.internal_puff_transverse = True



dirname_run = gwid+ "_" + opts.calibration+ "_"+ opts.approx+"_fmin" + str(fmin) +"_fmin-template"+str(fmin_template) +"_lmax"+str(opts.l_max) + "_"+opts.spin_magnitude_prior
if opts.online:
    dirname_run += "_onlineLLframes"
elif opts.use_online_psd:
    dirname_run += "_onlinePSD"
elif opts.link_bw_psds:
    dirname_run += "_fiducialBWpsd"
elif opts.make_bw_psds:
    dirname_run += "_manualBWpsd"
if opts.data_LI_seglen:
    dirname_run += "_LIseglen"+str(opts.data_LI_seglen)
if opts.assume_matter:
    dirname_run += "_with_matter"
if opts.assume_eccentric:
    dirname_run += "_with_eccentricity"
    if opts.use_meanPerAno:
        dirname_run += "_and_meanPerAno"
if opts.no_matter:
    dirname_run += "_no_matter"
if opts.assume_highq:
    dirname_run+="_highq"
if opts.assume_well_placed:
    dirname_run+="_placed"
if opts.playground_data:
    dirname_run = "playground_" + dirname_run
if not(opts.cip_sampler_method is None):
    dirname_run += "_" + opts.cip_sampler_method
if not(opts.cip_fit_method is None):
    dirname_run += "_" + opts.cip_fit_method
if opts.use_osg:
    dirname_run += '_OSG'
if opts.manual_postfix:
    dirname_run += opts.manual_postfix
# Override run directory name
if opts.use_rundir:
    dirname_run = opts.use_rundir
os.mkdir(dirname_run)
os.chdir(dirname_run)


if not(opts.use_ini is None):
    if opts.use_coinc is None:
        print( " coinc required for ini file operation at present ")
        sys.exit(1)
    # Load in event dictionary
    event_dict = retrieve_event_from_coinc(opts.use_coinc)
    # Create relevant sim_xml file to hold parameters (does not parse coinc)
    P=lalsimutils.ChooseWaveformParams()
    P.m1 = event_dict["m1"]*lal.MSUN_SI; P.m2=event_dict["m2"]*lal.MSUN_SI; P.s1z = event_dict["s1z"]; P.s2z = event_dict["s2z"]
    # Load in ini file to select relevant fmin, fref [latter usually unused]
#    config = ConfigParser.ConfigParser()
#    config.read(opts.use_ini)
    fmin_vals ={}
    fmin_fiducial = -1
    ifo_list = eval(config.get('analysis','ifos'))
    for ifo in ifo_list:
        fmin_vals[ifo] = unsafe_config_get(config,['lalinference','flow'])[ifo]
        fmin_fiducial = fmin_vals[ifo]
    event_dict["IFOs"] = ifo_list
    print( "IFO list from ini ", ifo_list)
    P.fmin = fmin_fiducial
    P.fref = unsafe_config_get(config,['engine','fref'])
    # default value for eccentricity is 0 for 'P'!  Only change this value from default if eccentricity is present, do NOT want to fill it with None in particular
    if not(event_dict['eccentricity'] is None):   
        P.eccentricity = event_dict["eccentricity"]
    if not(event_dict['meanPerAno'] is None):
        P.meanPerAno = event_dict["meanPerAno"]
    # Write 'target_params.xml.gz' file
    lalsimutils.ChooseWaveformParams_array_to_xml([P], "target_params")

    if opts.use_production_defaults:
        # use more workers for high-q triggers
        # worker scale = (1+2/q), max of 50
        q = P.m2/P.m1
        opts.cip_explode_jobs = int(np.min([int(2+3./q),50]))


helper_psd_args = ''
srate=4096  # default, built into helper, unwise to go lower, LI will almost never do higher
if opts.make_bw_psds:
    helper_psd_args += " --assume-fiducial-psd-files --fmax " + str(srate/2-1)

# Create provenance info : we want run to be reproducible
# for low-latency analysis, we can assume we have provenance?
if not(opts.skip_reproducibility): # not(assume_lowlatency):
        import shutil, json
        if opts.use_ini:
            shutil.copyfile(opts.use_ini, "local.ini") # copy into current directory
        os.mkdir("reproducibility")
        # Write this script and its arguments
#        thisfile = os.path.realpath(__file__)
#        shutil.copyfile(thisfile, "reproducibility/the_script_used.py")
        argparse_dict = vars(opts)
        with open("reproducibility/the_arguments_used.json",'w') as f:
                json.dump(argparse_dict,f)
        # Write commits
#        cmd = "(cd ${ILE_CODE_PATH}; git rev-parse HEAD) > reproducibility/RIFT.commit"
#        os.system(cmd)
        module_list = ['gwsurrogate',  'NRSur7dq2', 'scipy', 'numpy', 'sklearn', 'lalsimulation','lal']
        with open("reproducibility/module_versions", 'w') as f:
                for name in module_list:
                    try:
                        exec("import "+ name+"; val = "+name+".__version__")
                        f.write(name +" " +val+"\n")
                    except:
                        print( " No provenance for ", name)


# Run helper command
npts_it = 500
cmd = " helper_LDG_Events.py --force-notune-initial-grid   --propose-fit-strategy --propose-ile-convergence-options  --fmin " + str(fmin) + " --fmin-template " + str(fmin_template) + " --working-directory " + base_dir + "/" + dirname_run  + helper_psd_args  + " --no-enforce-duration-bound --test-convergence "
if opts.internal_ile_q_time_pregrid_factor is not None:
    cmd += " --internal-ile-q-time-pregrid-factor " + str(opts.internal_ile_q_time_pregrid_factor) + " "
if opts.internal_use_gracedb_bayestar:
    cmd += " --internal-use-gracedb-bayestar "
if opts.internal_use_amr:
    cmd += " --internal-use-amr " # minimal support performed in this routine, mainly for puff
if opts.rf_transverse_spin_coordinates:
    cmd += " --rf-transverse-spin-coordinates {} ".format(opts.rf_transverse_spin_coordinates)
if eccentric_phase_pipeline.requested(opts):
    cmd += eccentric_phase_pipeline.build_arguments(opts)
if opts.internal_use_aligned_phase_coordinates:
    cmd += " --internal-use-aligned-phase-coordinates "
if opts.internal_use_rescaled_transverse_spin_coordinates:
    cmd += " --internal-use-rescaled-transverse-spin-coordinates "
if not(opts.internal_use_amr) and not(opts.manual_initial_grid and not(opts.manual_initial_grid_supplements)):
    cmd+= " --propose-initial-grid "
if opts.force_initial_grid_size:
    cmd += " --force-initial-grid-size {} ".format(int(opts.force_initial_grid_size))
if opts.assume_matter:
        cmd += " --assume-matter "
        npts_it = 1000
        if opts.assume_matter_eos:
            cmd += " --assume-matter-eos {} ".format(opts.assume_matter_eos)
        if opts.assume_matter_but_primary_bh:
            cmd+= " --assume-matter-but-primary-bh "
        if opts.internal_tabular_eos_file:
            cmd += " --internal-tabular-eos-file {} ".format(opts.internal_tabular_eos_file)
        if opts.assume_matter_conservatively:
            cmd += " --assume-matter-conservatively "
if  opts.assume_nospin:
    cmd += " --assume-nospin "
else:  
  if is_analysis_precessing:
        cmd += " --assume-precessing-spin "
        npts_it = 1500
if is_analysis_eccentric:
    cmd += " --assume-eccentric "
    from RIFT.misc.eccentric_defaults import iteration_points
    # Physical intrinsic dimensions before eccentricity and its anomaly.
    dimensions = 2 + (0 if opts.assume_nospin else (6 if is_analysis_precessing else 2))
    if opts.assume_matter:
        dimensions += 1 if opts.assume_matter_but_primary_bh else 2
    if opts.use_meanPerAno:
        cmd += " --use-meanPerAno "
if opts.assume_highq:
    cmd+= ' --assume-highq  --force-grid-stretch-mc-factor 2'  # the mc range, tuned to equal-mass binaries, is probably too narrow. Workaround until fixed in helper
    npts_it =1000
if is_analysis_eccentric:
    npts_it = iteration_points(npts_it, dimensions, 1 + int(opts.use_meanPerAno))
if opts.internal_propose_converge_last_stage:
    cmd += " --propose-converge-last-stage "
if opts.internal_test_convergence_threshold: # pass argument if provided
    cmd += " --internal-test-convergence-threshold {}  ".format(opts.internal_test_convergence_threshold)
if not(opts.cip_fit_method is None):
    cmd += " --force-fit-method {} ".format(opts.cip_fit_method)
    if opts.cip_fit_method == 'rf':
        npts_it*=2 # more iteration points if we use RF ... not sane otherwise. Note for precession this is a large iteration size
    elif opts.cip_fit_method == 'quadratic' or opts.cip_fit_method == 'polynomial' or opts.use_quadratic_early or opts.use_cov_early:
        npts_it*=2 # more iteration points if we use some initial quadratic iterations ... they also benefit from more samples overall. Default description is for GP

if opts.internal_ile_use_lnL:
    cmd+= " --internal-ile-use-lnL "
if opts.internal_cip_use_lnL:
    cmd += " --internal-cip-use-lnL "
if opts.internal_ile_data_tukey_window_time:
    cmd += " --data-tukey-window-time {} ".format(opts.internal_ile_data_tukey_window_time)
if (opts.internal_ile_psd_common_window):
    cmd += " --psd-assume-common-window "
if not(opts.ile_n_eff is None):
    cmd += " --ile-n-eff {} ".format(opts.ile_n_eff)
if opts.limit_mc_range:
    cmd+= " --limit-mc-range  " + str(opts.limit_mc_range).replace(' ','')
if not(opts.force_mc_range is None):
    cmd+= " --force-mc-range  " + str(opts.force_mc_range).replace(' ','')
elif opts.scale_mc_range:
    cmd += " --scale-mc-range  " + str(opts.scale_mc_range).replace(' ','')
if not(opts.force_eta_range is None):
    cmd+= " --force-eta-range  " + str(opts.force_eta_range).replace(' ','')
if opts.allow_subsolar:
    cmd += " --allow-subsolar "
if opts.force_chi_max:
    cmd+= " --force-chi-max {} ".format(opts.force_chi_max)
if opts.force_chi_small_max:
    cmd+= " --force-chi-small-max {} ".format(opts.force_chi_small_max)
if opts.force_lambda_max:
    cmd+= " --force-lambda-max {} ".format(opts.force_lambda_max)
if opts.force_lambda_small_max:
    cmd+= " --force-lambda-small-max {} ".format(opts.force_lambda_small_max)    
if not(opts.gracedb_id is None): #  and (opts.use_ini is None):
    # --gracedb-id downloads coinc.xml, and allows use of PSD files in coinc.xml
    # Note providing coinc.xml will prevent attempting to download coinc from gracedb, but it is STILL needed to retrieve PSDs from it
    cmd +="  --gracedb-id " + gwid 
    if  opts.use_legacy_gracedb:
        cmd+= " --use-legacy-gracedb "
elif  not(opts.event_time is None):
    cmd += " --event-time " + format_gps_time(opts.event_time)
    if opts.use_ini:
        seglen = float(config['engine']['seglen'])
        data_start_time = opts.event_time - (seglen - 2)
        data_end_time = opts.event_time + 2
        cmd += " --data-start-time {}  --data-end-time {} ".format(data_start_time, data_end_time)
if opts.online:
        cmd += " --online "
if opts.playground_data:
        cmd += " --playground-data "
if opts.use_online_psd:
        cmd += " --use-online-psd "
if opts.data_LI_seglen:
        cmd += " --data-LI-seglen "+str(opts.data_LI_seglen)
if opts.assume_well_placed:
    cmd += " --assume-well-placed "
#if is_event_bns and not opts.no_matter:
#        cmd += " --assume-matter "
#        npts_it = 1000
if opts.internal_flat_strategy:
    cmd +=  " --test-convergence --propose-flat-strategy "
if opts.use_downscale_early:
    cmd += " --use-downscale-early "
if opts.use_gauss_early:
    cmd += " --use-gauss-early "
elif opts.use_quadratic_early:
    cmd += " --use-quadratic-early "
elif opts.use_gp_early:
    cmd += " --use-gp-early "
elif opts.use_cov_early:
    cmd += " --use-cov-early "
if opts.use_osg:
    cmd += " --use-osg "
    if not(opts.use_osg_file_transfer):
        cmd += " --use-cvmfs-frames "  # only run with CVMFS data, otherwise very very painful
if opts.use_ini:
    cmd += " --use-ini " + opts.use_ini
    cmd += " --sim-xml {}/target_params.xml.gz --event 0 ".format(base_dir + "/"+ dirname_run)  # full path to target_params.xml.gz
    if (opts.event_time is None):
        cmd += " --event-time " + str(event_dict["tref"])
    #
else:
    cmd += " --calibration-version " + opts.calibration 
if opts.use_online_psd_file:
    # Get IFO list from ini file
##    import ConfigParser
#    config = ConfigParser.ConfigParser()
#    config.read(opts.use_ini)
    ifo_list = eval(config.get('analysis','ifos'))
    # Create command line arguments for those IFOs, so helper can correctly pass then downward
    for ifo in ifo_list:
        cmd+= " --psd-file {}={}".format(ifo,opts.use_online_psd_file)
if "SNR" in event_dict:
    cmd += " --hint-snr {} ".format(event_dict["SNR"])
if not(opts.force_hint_snr is None):
    cmd += " --hint-snr {} ".format(opts.force_hint_snr)
if not(opts.event_time is None) and not(opts.manual_ifo_list is None):
    cmd += " --manual-ifo-list {} ".format(opts.manual_ifo_list)
if opts.ile_distance_prior:
    cmd += " --ile-distance-prior {} ".format(opts.ile_distance_prior)
if (opts.internal_marginalize_distance): #  and not opts.ile_distance_prior:
    cmd += "  --internal-marginalize-distance "  # note distance marginalization only in one code path (otherwise errors)
if (opts.internal_marginalize_distance_file ):
    cmd += " --internal-marginalize-distance-file {} ".format(opts.internal_marginalize_distance_file)
if not(opts.internal_distance_max is None):
    cmd += ' --internal-distance-max {} '.format(opts.internal_distance_max)
if opts.add_extrinsic:
    cmd += " --last-iteration-extrinsic "
if opts.internal_ile_freezeadapt:
    cmd += " --internal-propose-ile-convergence-freezeadapt "  # old-style O3: adaptation frozen after first point, no distance adapt (!)
if opts.internal_ile_adapt_log:
    cmd += " --internal-propose-ile-adapt-log "  # old-style O3: adaptation frozen after first point, no distance adapt (!)
if opts.internal_ile_auto_logarithm_offset:
    cmd += " --internal-ile-auto-logarithm-offset "
if opts.internal_ile_rotate_phase:
    cmd += " --internal-ile-rotate-phase "
# If user provides ini file *and* ini file has fake-cache field, generate a local.cache file, and pass it as argument
if opts.use_ini:
#    config = ConfigParser.ConfigParser()
#    config.read(opts.use_ini)
    if config.has_option("lalinference", "fake-cache"):
        # dictionary, entries are individual lcf files; we just need to concatenate their contents
        fake_cache_dict = unsafe_config_get(config,["lalinference","fake-cache"])
        fake_cache_fnames = [fake_cache_dict[x] for x in fake_cache_dict.keys()]
        cmd_cat = 'cat ' + ' '.join(fake_cache_fnames) + ' > local.cache'
        os.system(cmd_cat)
        cmd += " --cache local.cache --fake-data  "
if opts.fake_data_cache:
    cmd += " --cache {} --fake-data  ".format(opts.fake_data_cache)
    if len(event_dict["IFOs"]) >0 :
        short_list = " {} ".format(event_dict['IFOs'])        
        cmd += " --manual-ifo-list {} ".format(short_list.replace(' ',''))
print( cmd)
helper_status = os.system(cmd)
if eccentric_phase_pipeline.requested(opts):
    if helper_status != 0:
        raise RuntimeError('Helper failed before freezing the eccentric-phase mass anchor')
    from RIFT.misc import eccentric_phase_policy
    eccentric_phase_build = eccentric_phase_policy.read_into(opts)
    if not opts.skip_reproducibility:
        with open('reproducibility/the_arguments_used.json','w') as f:
            json.dump(vars(opts),f)
# we MUST make helper_ile_args.txt
if not(os.path.exists('helper_ile_args.txt')):
    print(" FAILURE: helper call failed to generate required file helper_ile_args.txt")
    sys.exit(1)
#sys.exit(0)

# Create distance maximum (since that is NOT always chosen by the helper, and makes BNS runs needlessly much more painful!)
observing_run = 'O3'
if (opts.use_ini is None):
 try:
  with open("event.log",'r') as f:
    lines = f.readlines()
    for line in lines:
        if 'ime:' in line:  # look for Event time, Event Time, etc
            tref = float(line.split(' ')[-1])
            observing_run = get_observing_run(tref)
        if 'hirp' in line:
            mc_Msun = float(line.split(' ')[-1])
 except:
   print( " Failure parsing event.log")
else:
    # use sim_xml produced above to generate necessary parameters
    t_ref = P.tref
    mc_Msun = P.extract_param('mc')/lal.MSUN_SI
snr_fac=1
#mc_Msun = P.extract_param('mc')/lal.MSUN_SI
try:
    dmax_guess =(1./snr_fac)* 2.5*2.26*typical_bns_range_Mpc[observing_run]* (mc_Msun/1.2)**(5./6.)
    dmax_guess = np.min([dmax_guess,10000]) # place ceiling
except:
    print( " ===> Defaulting to maximum distance <=== ")
    dmax_guess = 10000
# Last stage of commands done by other tools: too annoying to copy stuff over and run the next generation of the pipeline
instructions_ile = np.loadtxt("helper_ile_args.txt", dtype=str)  # should be one line
line = ' '.join(instructions_ile)
if opts.internal_ile_n_max:
    line = line.replace('--n-max 4000000 ', '--n-max ' + str(opts.internal_ile_n_max)+" ")
line += " --l-max " + str(opts.l_max) 
if 'data-start-time' in line and 's1z' in event_dict:  # only call this if we have (a) fixed time interval and (b) CBC parameters for event
    # Print warnings based on duration and fmin
    line_dict = unsafe_parse_arg_string_dict(line)
    data_start_time = float(line_dict['data-start-time'])
    data_end_time = float(line_dict['data-end-time'])
    P.m1 = event_dict["m1"]*lal.MSUN_SI; P.m2=event_dict["m2"]*lal.MSUN_SI; P.s1z = event_dict["s1z"]; P.s2z = event_dict["s2z"]
    P.fmin = opts.fmin  #  fmin we will use internally
    if opts.fmin_template:
        P.fmin = opts.fmin_template
    if opts.l_max > 2 and (("IMRPhenomXP" in opts.approx) or ('XO4a' in opts.approx)):
        # fmin is start for all modes.   If Lmax>2, use fmin*(2/Lmax) to estimate starting frequecy
        P_temp = P.copy()
        P_temp.fmin *= 2./opts.l_max
        t_HM = lalsimutils.estimateWaveformDuration(P_temp)
        if  data_end_time - data_start_time < t_HM/2:
            print("""  WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING 
Your choice of fmin, lmax, and approximant suggests waveform wraparound will occur.  We recommend a longer segment length
"""
)
    elif opts.l_max > 2 and opts.fmin_template:
        # all modes start at the same time, possibly with different frequencies. Starting frequency needs to be reduced 
        # User has specified fmin_template, and therefore overridden our default plan to lower the starting frequency
        if opts.l_max/2 * opts.fmin_template > opts.fmin:
            print(" WARNING WARNING WARNING: You have modes starting in band. You should probably reduce your starting frequency")
if (opts.use_ini is None) and not('--d-max' in line):
    line += " --d-max " + str(dmax_guess)
if opts.ile_distance_prior:
    line += " --d-prior {} ".format(opts.ile_distance_prior)
if opts.fix_bns_sky:
    line +=" --declination " + str(opts.declination) + " --right-ascension " + str(opts.right_ascension)
if opts.ile_force_gpu:
    line +=" --force-gpu-only "
sur_location_prefix = "my_surrogates/nr_surrogates/"
if 'GW_SURROGATE' in os.environ:
    sur_location_prefix='surrogate_downloads/'
if opts.use_osg:
    sur_location_prefix = "/"
if opts.use_gwsignal:
    line += " --use-gwsignal  --approx " + opts.approx
elif opts.use_gwsurrogate and 'NRHybSur' in opts.approx:
        line += " --rom-group {} --rom-param NRHybSur3dq8.h5 --approx {} ".format(sur_location_prefix,opts.approx)
elif opts.use_gwsurrogate and "NRSur7dq2" in opts.approx:
        line += " --rom-group {} --rom-param NRSur7dq2.h5 --approx {}  ".format(sur_location_prefix,opts.approx)
elif opts.use_gwsurrogate and "NRSur7dq4" in opts.approx:
        line += " --rom-group {} --rom-param NRSur7dq4.h5  --approx {}".format(sur_location_prefix,opts.approx)
elif manual_gwsignal or lalsimutils.is_lalsimulation_approximant(opts.approx):
        line += " --approx " + opts.approx
else:
        print( " Unknown approx ", opts.approx)
        sys.exit(1)
if opts.internal_ile_reset_adapt or ((opts.ile_sampler_method =='adaptive_cartesian_gpu' or not(opts.ile_sampler_method)) and not(opts.internal_ile_freezeadapt) ):
    # force reset if
    #   - requested or
    #   - AC + not freezeadapt
    line += " --force-reset-all "
if opts.internal_ile_interpolate_time:
    line += " --interpolate-time True "
if not(opts.manual_extra_ile_args is None):
    line += " {} ".format(opts.manual_extra_ile_args)  # embed with space on each side, avoid collisions
if opts.internal_ile_force_adapt_all:
    line += " --force-adapt-all "
if not(opts.ile_sampler_method is None):
    line += " --sampler-method {} ".format(opts.ile_sampler_method)
if opts.internal_ile_sky_network_coordinates:
    line += " --internal-sky-network-coordinates "
if opts.internal_ile_sky_network_coordinates_raw:
    line += " --internal-sky-network-coordinates-raw "
if opts.ile_no_gpu or opts.ile_sampler_method ==  "AV":  # make sure we are using the standard code path if not using GPUs
    line += " --force-xpy " 
if opts.internal_ile_force_noreset_adapt:
    line = line.replace(' --force-reset-all ', ' ')
if opts.internal_mitigate_fd_J_frame == 'L_frame':
    line += " --internal-waveform-fd-L-frame "
if opts.internal_ile_inv_spec_trunc_time:
    line = line.replace("inv-spec-trunc-time 0 ","inv-spec-trunc-time {} ".format(opts.internal_ile_inv_spec_trunc_time))
if opts.internal_ile_srate_internal:
    line += " --srate-internal {} ".format(opts.internal_ile_srate_internal)
# strictly the next argument only does anything at the extrinsic step, otherwis it is ignored
if opts.internal_ile_srate_time_resampling:
    line += " --srate-resample-time-marginalization {} ".format(opts.internal_ile_srate_time_resampling)
line = _equatorial_sky_pins(line)
if opts.ile_sample_psi_j:
    # Both the iterative and the final extrinsic workers inherit this line.
    flags = _psi_j_ile_flags(line, parser)
    if "--use-gwsignal" in flags and opts.approx != "SEOBNRv5PHM":
        parser.error("--ile-sample-psi-j supports GWSignal only for SEOBNRv5PHM")
    for flag in ("--time-marginalization", "--vectorized", "--gpu", "--force-xpy", "--sample-psi-j"):
        if flag not in flags:
            line += " " + flag + " "

if eccentric_phase_pipeline.requested(opts):
    eccentric_phase_policy.check_final_ile(eccentric_phase_build,line)
# Check the final bytes, including manual arguments and helper/version skew.
refuse_unless_q_time_pregrid_emitted(
    opts.internal_ile_q_time_pregrid_factor, line, "args_ile.txt")
with open('args_ile.txt','w') as f:
        f.write(line)

# ILE transfer file list
#  if arguments provided, append (usually empty file/nonexistent)
if opts.ile_additional_files_to_transfer or opts.internal_ile_check_good_enough:
    extra_files = ''
    if opts.ile_additional_files_to_transfer:
        extra_files = opts.ile_additional_files_to_transfer
        if opts.internal_ile_check_good_enough:
            extra_files += ','
    if opts.internal_ile_check_good_enough:
        extra_files += 'ile_check_good_enough'
    print(" Supplementary transfer request ",extra_files) 
    my_files = list(map(lambda x: x.split(),extra_files.split(','))) # split on , remove whitespace
    my_files = sum(my_files, []) # flatten the list
    my_files = [x for x in my_files if x]  # remove empty elements
    print("  File transfer request resolves to ", my_files)
    with open("helper_transfer_files.txt",'a') as f:
        for line in my_files:
            f.write(line + "\n")


#os.system("cp helper_test_args.txt args_test.txt")
with open ("helper_test_args.txt",'r') as f:
    line = f.readline()
    if opts.add_extrinsic: 
        # We NEVER want to terminate if we're doing extrinsic at the end.  Block termination, so extrinsic occurs on schedule
        line += " --always-succeed "
    if opts.manual_extra_test_args:
        line += " {} ".format(opts.manual_extra_test_args)  # avenue to add extra tests or change test settings
    with open("args_test.txt",'w') as g:
        g.write(line)

# CIP
#   - modify priors to be consistent with the spin priors used in the paper
#   - for the BNS, set chi_max
with open("helper_cip_arg_list.txt",'r') as f:
        raw_lines = f.readlines()

# RF transverse opt-in: the helper may switch an unforced fit to rf. Build the DAG as an
# explicit --cip-fit-method rf run (flat CIP workers).
if opts.rf_transverse_spin_coordinates and opts.cip_fit_method is None and any(
        '--fit-method rf' in ' '.join(line.split()) for line in raw_lines):
    opts.cip_fit_method = 'rf'
    npts_it *= 2  # as for explicit rf, above
    print(" RF transverse-spin: helper selected rf; building as --cip-fit-method rf ")

# MODIFY EXPLODE REQUEST
if opts.cip_explode_jobs_auto and event_dict["SNR"]:
    snr = event_dict["SNR"]
    q = P.m2/P.m1
    n_max_jobs=1000
    n_jobs_normal_guess =  2+2*int( (1./q)*np.power(np.max([(snr/15),1]), 1.3) )  # increase number of workers linearly with SNR**1.3 and with mass ratio
    n_jobs_normal_actual = np.min([n_jobs_normal_guess,n_max_jobs])
    n_jobs_final_actual = np.min([2*n_jobs_normal_guess,n_max_jobs])
    if opts.assume_matter:   # more workers for matter physics jobs
        n_jobs_normal_actual *=2; 
        n_jobs_final_actual *=2
    if opts.cip_explode_jobs_auto_scale:
        n_jobs_normal_actual *= opts.cip_explode_jobs_auto_scale; n_jobs_normal_actual = int(n_jobs_normal_actual)
        n_jobs_final_actual *=  opts.cip_explode_jobs_auto_scale; n_jobs_final_actual =int(n_jobs_final_actual )
    print("  AUTO-EXPLODE GUESS {} {} {} ", n_jobs_normal_guess, n_jobs_normal_actual,n_jobs_final_actual)
    opts.cip_explode_jobs = n_jobs_normal_actual
    opts.cip_explode_jobs_last = n_jobs_final_actual
if opts.cip_explode_jobs_auto:
     n_eff_last_target_orig = opts.n_output_samples_last/opts.cip_explode_jobs_last
     if n_eff_last_target_orig > 300:
          opts.cip_explode_jobs_last = int(opts.n_output_samples_last/300)
          print("  LARGE OUTPUT SAMPLES, CHANGING FINAL EXPLODE to keep n_eff in CIP reasonable ", opts.cip_explode_jobs_last)

    
def cip_n_eff_for_group(is_last, n_sample_target, n_workers, n_workers_last, cap_neff,
                        neff_internal=None, neff_internal_last=None, neff_lower_bound=None):
    """Per-worker CIP --n-eff for one iteration group.

    With the three overrides unset this is the historical value, unchanged.
    """
    if not is_last:
        n_eff = int(n_sample_target/n_workers)
        n_eff = np.amin([cap_neff/n_workers + 1, n_eff]) # n_eff: make sure to do *less* than the limit. Lowering this saves immensely on internal/exploration runtime
        if neff_internal is not None:
            n_eff = neff_internal
    else:
        n_eff = int(n_sample_target/n_workers_last)
        if neff_internal_last is not None:
            n_eff = neff_internal_last
    if (neff_lower_bound is not None) and (n_eff < neff_lower_bound):
        n_eff = neff_lower_bound
    return n_eff

# Add arguments to the file we will use
instructions_cip = list(map(lambda x: x.rstrip().split(' '), raw_lines))#np.loadtxt("helper_cip_arg_list.txt", dtype=str)
n_iterations =0
lines  = []
for indx in np.arange(len(instructions_cip)):
    print(instructions_cip[indx])
    if instructions_cip[indx][0] == 'Z':
        n_iterations += 1
    elif instructions_cip[indx][0][0] == 'G':
        n_G = int(instructions_cip[indx][0][1:])
        n_iterations += n_G
    else:
        n_iterations += int(instructions_cip[indx][0])
    line = ' ' .join(instructions_cip[indx])
    n_max_cip = 100000000;  # 1e8; doing more than this requires special memory management within the integrators in general. This lets us get a decent number of samples even with one worker for hard problems
    # if (opts.cip_sampler_method == "GMM") or (opts.cip_sampler_method == 'adaptive_cartesian_gpu'):
    #     n_max_cip *=3   # it is faster, so run longer; helps with correlated-sampling cases
    n_sample_target=opts.n_output_samples
    if indx < len(instructions_cip)-1: # on all but last iteration, cap the number of points coming out : this drives the total amount of work for AMR, etc!
        n_sample_target= np.min([opts.n_output_samples,10*opts.internal_cip_cap_neff])
    n_workers = 1
    if opts.cip_explode_jobs:
        n_workers = opts.cip_explode_jobs
    n_workers_last =n_workers
    if opts.cip_explode_jobs_last:
        n_workers_last = opts.cip_explode_jobs_last
    n_eff_cip_here = cip_n_eff_for_group(indx == len(instructions_cip)-1, n_sample_target, n_workers, n_workers_last, opts.internal_cip_cap_neff,
                                         neff_internal=opts.internal_cip_neff_internal,
                                         neff_internal_last=opts.internal_cip_neff_internal_last,
                                         neff_lower_bound=opts.internal_cip_neff_lower_bound)
    n_sample_min_per_worker = int(n_eff_cip_here/100)+2  # need at least 2 samples, and don't have any worker fall down on the job too much compared to the target

    # Analyze the iteration report
    n_eff_expected_max_easy = 1e-2 * n_max_cip
    n_eff_expected_max_hard = 1e-7 * n_max_cip
    print( " cip iteration group {} : n_eff likely will be between {} and {}, you are asking for at least {} and targeting {}".format(indx,n_eff_expected_max_easy, n_eff_expected_max_hard, n_sample_min_per_worker,n_eff_cip_here))

    line +=" --n-output-samples {}  --n-eff {} --n-max {}  --fail-unless-n-eff {}  --downselect-parameter m2 --downselect-parameter-range [{},{}] ".format(int(n_sample_target/n_workers), n_eff_cip_here, n_max_cip,n_sample_min_per_worker, opts.force_comp_min,opts.force_comp_max)
    if not(opts.allow_subsolar or opts.force_comp_min or opts.force_comp_max):
        line += "  --downselect-parameter m2 --downselect-parameter-range [1,1000] "
    if not(opts.cip_fit_method is None):
        line = line.replace('--fit-method gp ', '--fit-method ' + opts.cip_fit_method)  # should not be called, see --force-fit-method argument to helper
    if not (opts.cip_sampler_method is None):
        line += " --sampler-method "+opts.cip_sampler_method
        if  (opts.cip_sampler_method == 'portfolio'):
            if opts.cip_sampler_portfolio_list is None:
                print(" FAILURE: portfolio requires options. No default!")
                sys.exit(1)
            port_names = opts.cip_sampler_portfolio_list.split(',')
            for name in port_names:
                line += " --sampler-portfolio {} ".format(name.strip())
            if opts.cip_sampler_oracle_list:
                oracle_names = opts.cip_sampler_oracle_list.split(',')
                for name in oracle_names:
                    line += " --sampler-oracle {} ".format(name.strip())                
    if opts.internal_cip_temper_log:
        line += " --internal-temper-log "
    if opts.internal_cip_tripwire:
        line += " --tripwire-fraction {} ".format(opts.internal_cip_tripwire)
    line += prior_args_lookup[opts.spin_magnitude_prior]

    if opts.cip_internal_use_eta_in_sampler:
        line = line.replace('parameter delta_mc','parameter eta')
    if opts.cip_fit_method == 'quadratic' or opts.cip_fit_method == 'polynomial':
        line = line.replace('parameter delta_mc', 'parameter-implied eta --parameter-nofit delta_mc')     # quadratic fit needs eta coordinate. Should be done by helper ideally
    if opts.use_quadratic_early or opts.use_cov_early and indx < 1:
        line = line.replace('parameter delta_mc', 'parameter-implied eta --parameter-nofit delta_mc')     # quadratic or cov fit needs eta coordinate
    if opts.force_lambda_no_linear_init:
        line = line.replace("--prior-lambda-linear", "")  # remove this line, usually used in iteration0
    if opts.hierarchical_merger_prior_1g:
        # Must use mtotal, q coordinates!  Change defaults
        line = line.replace('parameter mc', 'parameter mtot')
        line = line.replace('parameter delta_mc', 'parameter q')
        line += " --prior-tapered-mass-ratio "
    elif opts.hierarchical_merger_prior_2g:
        # Must use mtotal, q coordinates! Change defaults
        line = line.replace('parameter mc', 'parameter mtot')
        line = line.replace('parameter delta_mc', 'parameter q')
        line += " --prior-gaussian-mass-ratio --prior-gaussian-spin1-magnitude "   # should require precessing analysis
    elif opts.assume_highq and ('s1z' in line):
        if opts.cip_sampler_method not in {'GMM', 'AV', 'portfolio'}:
            print("  ASSUME HIGHQ FAIL  - currently only GMM/AV/portfolio ")
        else:
            line += " --sampler-method {} --internal-correlate-parameters 'mc,delta_mc,s1z' ".format(opts.cip_sampler_method)
            if 's1z_bar' in line:
                # FIRST attempt to replace with commas, note previous line
                line = line.replace("mc,s1z'", "mc,s1z_bar'")
    elif opts.internal_correlate_default and ('s1z' in line) and opts.cip_sampler_method == 'GMM':
        # currently ONLY implementing correlations for GMM
        my_sampler_method='GMM'  # Warning can override default sampler setting if not careful!
        if opts.cip_sampler_method:
            my_sampler_method = opts.cip_sampler_method
        addme = " --sampler-method {} --internal-correlate-parameters 'mc,delta_mc,s1z,s2z' ".format(my_sampler_method)
        if 's1z_bar' in line:
            # FIRST attempt to replace with commas, note previous line
            addme = addme.replace('s1z,', 's1z_bar,')
            addme = addme.replace('s2z', 's2z_bar')
        if opts.assume_precessing and ('cos_theta1' in line): # if we are in a polar coordinates step, change the correlated parameters. This is suboptimal.
            addme = addme.replace(',s1z,s2z', ',chi1,cos_theta1')
        # For high-q triggers, don't waste time correlating s2z
        if 'm2' in event_dict:
            if event_dict['m2']/event_dict['m1']< 0.4:
                addme = " --sampler-method {} --internal-correlate-parameters 'mc,delta_mc,s1z' ".format(my_sampler_method)
                if 's1z_bar' in line:
                    addme = addme.replace("mc,s1z'", "mc,s1z_bar'")
            if opts.assume_precessing and ('cos_theta1' in line): # if we are in a polar coordinates step, change the correlated parameters. This is suboptimal.
                addme = addme.replace(',s1z' ',chi1,cos_theta1')
        line += addme

    if opts.cip_sigma_cut:
        line += " --sigma-cut {} ".format(opts.cip_sigma_cut)

    # on last iteration, usually don't want to use correlated sampling if precessing, need to change coordinates
    if opts.approx in lalsimutils.waveform_approx_limit_dict:
        chi_max = lalsimutils.waveform_approx_limit_dict[opts.approx]["chi-max"]
        if not(opts.force_chi_max is None):
            chi_max = opts.force_chi_max
        q_min = lalsimutils.waveform_approx_limit_dict[opts.approx]["q-min"]
        eta_min = q_min/(1+q_min)**2
        line += " --chi-max {}  ".format(chi_max)
        # Secondary body can also have spin, allow us to force its range
        if opts.force_chi_small_max:
            line += " --chi-small-max {} ".format(opts.force_chi_small_max)
        # Parse arguments, impose limit based on the approximant used, as described above
#        import StringIO
        my_parser = argparse.ArgumentParser()
        my_parser.add_argument("--eta-range")
        my_opts, unknown_opts =my_parser.parse_known_args(line.split())
        eta_range_orig = eval(my_opts.eta_range)
        eta_range_revised = [np.max([eta_min,eta_range_orig[0]]),np.min([1,eta_range_orig[1]])]
        line=line.replace("--eta-range "+my_opts.eta_range,"--eta-range "+str(eta_range_revised))
        # Ideally, load in initial grid, and remove points outside the targeted range
        # IMPLEMENT THIS
        
        # Lambda range
        if opts.force_lambda_max:
            line += " --lambda-max  {} ".format(opts.force_lambda_max)
        if opts.force_lambda_small_max:
            line += " --lambda-small-max  {} ".format(opts.force_lambda_small_max)

    if opts.fit_save_gp:
        line += " --fit-save-gp my_gp "  # fiducial filename, stored in each iteration
    if not eccentric_phase_pipeline.requested(opts):
        line += " --eccentricity-prior {}".format(opts.eccentricity_prior)
    if opts.assume_eccentric and not eccentric_phase_pipeline.requested(opts):
        if opts.use_meanPerAno:
            line += " --parameter meanPerAno --use-meanPerAno "
        if opts.use_eccentricity_squared:
            line += " --use-eccentricity --parameter eccentricity_squared "
        elif opts.use_eccentricity_ln:
            line += " --use-eccentricity --parameter eccentricity_ln "
        else:
            line += " --use-eccentricity --parameter eccentricity "
        # if opts.use_eccentricity_squared:
        #     if opts.use_meanPerAno:
        #         if not(opts.internal_use_aligned_phase_coordinates):
        #             line = line.replace('parameter mc', 'parameter mc --parameter eccentricity_squared --use-eccentricity --parameter meanPerAno --use-meanPerAno')
        #         else:
        #             line = line.replace('parameter-nofit mc', 'parameter-nofit mc --parameter eccentricity_squared --use-eccentricity --parameter meanPerAno --use-meanPerAno')
        #     else:
        #         if not(opts.internal_use_aligned_phase_coordinates):
        #             line = line.replace('parameter mc', 'parameter mc --parameter eccentricity_squared --use-eccentricity')
        #         else:
        #             line = line.replace('parameter-nofit mc', 'parameter-nofit mc --parameter eccentricity_squared --use-eccentricity')
        # else:
        #     if opts.use_meanPerAno:
        #         if not(opts.internal_use_aligned_phase_coordinates):
        #              line = line.replace('parameter mc', 'parameter mc --parameter eccentricity --use-eccentricity --parameter meanPerAno --use-meanPerAno')
        #         else:
        #              line = line.replace('parameter mc', 'parameter mc --parameter eccentricity --use-eccentricity --parameter meanPerAno --use-meanPerAno')
        #     else:
        #         if not(opts.internal_use_aligned_phase_coordinates):
        #             line = line.replace('parameter mc', 'parameter mc --parameter eccentricity --use-eccentricity')
        #         else:
        #             line = line.replace('parameter-nofit mc', 'parameter-nofit mc --parameter eccentricity --use-eccentricity')
        if not(opts.force_ecc_max is None):
            ecc_max = opts.force_ecc_max
            line += " --ecc-max {}  ".format(ecc_max)
        if not(opts.force_ecc_min is None):
            ecc_min = opts.force_ecc_min
            line += " --ecc-min {}  ".format(ecc_min)
        if not(opts.force_meanPerAno_max is None):
            meanPerAno_max = opts.force_meanPerAno_max
            line += " --meanPerAno-max {}  ".format(meanPerAno_max)
        if not(opts.force_meanPerAno_min is None):
            meanPerAno_min = opts.force_meanPerAno_min
            line += " --meanPerAno-min {}  ".format(meanPerAno_min)
    if not(opts.manual_extra_cip_args is None):
        line += " {} ".format(opts.manual_extra_cip_args)  # embed with space on each side, avoid collisions
    line += "\n"
    lines.append(line)

if opts.cip_quadratic_first:
    lines[0]=lines[0].replace(' --fit-method gp ', ' --fit-method quadratic ')
    lines[0]=lines[0].replace(' --parameter delta_mc ', ' --parameter eta ')   # almost without fail we are using mc, delta_mc, xi  as zeroth layer

if opts.assume_eccentric and not eccentric_phase_pipeline.requested(opts):
    # iteration 0 is eccentricity_squared and nofit meanPerAno
    lines[0] = lines[0].replace('--parameter eccentricity ','--parameter eccentricity_squared ')
    if opts.use_meanPerAno:
        lines[0] = lines[0].replace('--parameter meanPerAno ','--parameter-nofit meanPerAno ')
        if opts.internal_cip_use_periodic_ecc_vars:
            extra_line  =lines[0].replace('parameter eccentricity_squared', 'parameter-implied ecc_cos_meanPerAno --parameter-implied ecc_sin_meanPerAno --parameter-nofit eccentricity')
            lines.insert(1,extra_line)
            n_iterations +=1 
            #for indx in range(2, len(lines)):
            #lines[indx] = lines[indx].replace('parameter eccentricity ', 'parameter-implied ecc_cos_meanPerAno --parameter-implied ecc_sin_meanPerAno --parameter-nofit eccentricity ')
            #lines[indx] = lines[indx].replace('parameter meanPerAno' 'parameter-nofit meanPerAno')

if opts.internal_use_amr:
    lines =[ ] 
    # Manually implement aligned spin.  Should parse some of this from ini file ...
    print(" AMR prototype: Using hardcoded aligned-spin settings, setting arguments")
    internal_overlap_threshold = 0.001 # smallest it should be
    # if "SNR" in event_dict:
    #     internal_overlap_threshold = np.max([internal_overlap_threshold, 0.5*(6./event_dict["SNR"])**2])  # try to 
    internal_overlap_threshold = 1- internal_overlap_threshold
    amr_coord_dist  = "mchirp_eta"
    if opts.internal_use_aligned_phase_coordinates:
        amr_coord_dist = "mu1_mu2_q_s2z"
    lines += ["10 --no-exact-match --overlap-threshold {} ".format(internal_overlap_threshold) + " --distance-coordinates {} --verbose   --refine ".format(amr_coord_dist)+base_dir + "/" + dirname_run + "/intrinsic_grid_all_iterations.hdf --max-n-points 1000 --n-max-output 5000 " ]
    if opts.internal_use_amr_bank:
        lines[0] +=" --intrinsic-param mass1 --intrinsic-param mass2 "  # output by default written this way for bank files
    else:
        lines[0] +=" --intrinsic-param mchirp --intrinsic-param {} ".format(amr_q_coord)     # if we built the bank, we used mc, eta/q coordinates
    if not(opts.assume_nospin):
        lines[0] += " --intrinsic-param spin1z "
        if not(opts.assume_lowlatency_tradeoffs):
            lines[0] += " --intrinsic-param spin2z "

# Final CIP lines, from any route (e.g. --manual-extra-cip-args), must not carry a
# retired RF mode; fail here rather than in every CIP job after ILE.
from RIFT.misc.rf_transverse_spin import retired_problem
for line in lines:
    if retired_problem(line):
        raise ValueError(retired_problem(line))

if eccentric_phase_pipeline.requested(opts):
    eccentric_phase_build=eccentric_phase_policy.finalize_map(opts,eccentric_phase_build,lines)
    if not opts.skip_reproducibility:
        with open('reproducibility/the_arguments_used.json','w') as f:
            json.dump(vars(opts),f)
    lines = [eccentric_phase_pipeline.stage_arguments(line,
        opts.eccentric_phase_reference_frequency,opts.eccentric_phase_target_frequency,
        **eccentric_phase_models.worker_options(opts)) for line in lines]
    if not any(eccentric_phase_pipeline.FLAG in line for line in lines):
        raise ValueError('No CIP stage fits native eccentricity/anomaly for the requested effective coordinates')

with open("args_cip_list.txt",'w') as f:
   if opts.assume_eccentric and not opts.internal_use_amr:
       lines = configure_eccentricity_prior(lines, opts.eccentricity_prior)
   # The final CIP group produces both the published posterior and the downstream grid,
   # so it gets the duplicate-free fair draw (capped at sum(w)/max(w)).  Internal
   # iterations keep the fair draw with duplicates allowed, so successive iterations feed
   # an unbiased convergence test.  AMR arg lines drive a different executable that does
   # not accept the flag, so that path is left untouched.
   if not(opts.internal_use_amr):
       lines = flag_final_group_unique(lines)
   for line in lines:
           f.write(line.rstrip("\n") + "\n")

# Write test file
# with open("args_test.txt",'w') as f:
#     test_args = " --method lame  --parameter m1 "
#     if not(opts.internal_use_amr):   # ALWAYS run the test with AMR
#         test_args +=  " --always-succeed  "
#     else:
#         test_args += " --threshold 0.02 "
#     f.write("X  "+test_args)


# Write puff file
#puff_params = " --parameter mc --parameter delta_mc --parameter chieff_aligned "
puff_max_it =4
#  Read puff args from file, if present
try:
    with open("helper_puff_max_it.txt",'r') as f:
        puff_max_it = int(f.readline())
except:
    print( " No puff file ")

instructions_puff = np.loadtxt("helper_puff_args.txt", dtype=str)  # should be one line
puff_params = ' '.join(instructions_puff)
if opts.internal_puff_transverse:
    puff_params = puff_params.replace('--parameter chieff_aligned', '--parameter s1z_bar --parameter s2z_bar ')
    puff_params +=  ' --parameter phi1 --parameter phi2 --parameter chi1_perp_u --parameter chi2_perp_u '
if eccentric_phase_pipeline.requested(opts):
    puff_params = eccentric_phase_pipeline.puff_arguments(puff_params,
        opts.eccentric_phase_reference_frequency,opts.eccentric_phase_target_frequency,
        **eccentric_phase_models.worker_options(opts))
if opts.assume_matter:
#    puff_params += " --parameter LambdaTilde "  # should already be present
    puff_max_it +=5   # make sure we resolve the correlations
if opts.assume_eccentric:
    from RIFT.misc.eccentric_defaults import override_puff_eccentricity
    puff_params = override_puff_eccentricity(
        puff_params, opts.force_ecc_min, opts.force_ecc_max, opts.eccentricity_prior,
        logarithmic=opts.use_eccentricity_ln)
if opts.assume_highq:
        puff_params = puff_params.replace(' delta_mc ', ' eta ')  # use natural coordinates in the high q strategy. May want to do this always
        puff_max_it +=3
                                                                                                                                
with open("args_puff.txt",'w') as f:
        puff_args =''  # note used below
        if opts.assume_nospin:
            puff_args=puff_params
        elif opts.force_chi_max and not(opts.force_chi_small_max):
            puff_args = puff_params + " --downselect-parameter chi1 --downselect-parameter-range [0,{}]  ".format(opts.force_chi_max)
        elif not(opts.force_chi_max) and (opts.force_chi_small_max):
            puff_args = puff_params + " --downselect-parameter chi2 --downselect-parameter-range [0,{}]  ".format(opts.force_chi_small_max)
        elif opts.force_chi_max and opts.force_chi_small_max:
            puff_args = puff_params + " --downselect-parameter chi1 --downselect-parameter-range [0,{}] --downselect-parameter chi2 --downselect-parameter-range [0,{}] ".format(opts.force_chi_max, opts.force_chi_small_max)
        elif not(opts.force_chi_max) and not(opts.force_chi_small_max):  # nothing set, default, forcce downselect on both spins
            puff_args = puff_params + " --downselect-parameter chi1 --downselect-parameter-range [0,1] --downselect-parameter chi2 --downselect-parameter-range [0,1] "
        else:
            puff_args = puff_params # passthrough case, should not happen ...
        if opts.assume_matter  and not(opts.assume_matter_but_primary_bh):
            lambda_max = 5000
            lambda_small_max=5000
            if opts.force_lambda_max:
                lambda_max = opts.force_lambda_max
            if opts.force_lambda_small_max:
                lambda_small_max = opts.force_lambda_small_max
            # Prevent negative lambda accidentally from puff
            puff_args += " --downselect-parameter lambda1 --downselect-parameter-range [0,{}] --downselect-parameter lambda2 --downselect-parameter-range [0,{}] ".format(lambda_max, lambda_small_max)
        if opts.assume_matter  and opts.assume_matter_but_primary_bh:
#            lambda_max = 0
            lambda_small_max=5000
#            if opts.force_lambda_max:
#                lambda_max = opts.force_lambda_max
            if opts.force_lambda_small_max:
                lambda_small_max = opts.force_lambda_small_max
            # Prevent negative lambda accidentally from puff
            puff_args += " --downselect-parameter lambda2 --downselect-parameter-range [0,{}] ".format(lambda_small_max)
        if False: #opts.cip_fit_method == 'rf':
            # RF can majorly overfit and create 'voids' early on, eliminate the force-away
            # Should only do this in the INITIAL puff, not all, to avoid known problems later
            puff_args = puff_args.replace(unsafe_parse_arg_string(puff_args,'force-away'),'')
        if opts.data_LI_seglen:
                puff_args+= " --enforce-duration-bound " +str(opts.data_LI_seglen)
        if opts.internal_use_force_away:
            puff_args = puff_args.replace(unsafe_parse_arg_string(puff_args,'force-away')," --force-away {} ".format(str(opts.internal_use_force_away)))
        if not(opts.manual_extra_puff_args is None):
            puff_args += " {} ".format(opts.manual_extra_puff_args)  # embed with space on each side, avoid collisions
        from RIFT.misc import periodic_puff_pipeline
        puff_args = periodic_puff_pipeline.arguments(puff_args, opts.puff_periodic_mode)
        f.write("X " + puff_args)

if opts.internal_puff_mu_random_transverse:
    from RIFT.misc import mu_puffball_pipeline
    # The refinement grid has measured transverse covariance. The early aligned
    # grid does not: keep its RANDOM transverse discovery out of that covariance.
    # Each puff line is paired with a CIP batch, including its count/Z/G prefix.
    # Keep args_puff.txt as the legacy single configuration for other consumers.
    scheduled_puff_args = mu_puffball_pipeline.stage_arguments(lines, puff_args)
    with open('args_puff_list.txt', 'w') as f:
        f.write('\n'.join(scheduled_puff_args) + '\n')
    # Ensure the first batch can actually puff. Preserve the existing stop
    # policy for subsequent outer batches; subdags retain their normal policy.
    puff_max_it = max(puff_max_it, int(lines[0].split()[0].lstrip('G')) - 1)


# Create archive dag.  Based on Udall's experience/code
#    * if ini file, use it
#    * PSD files: will need to convert from XML.  Will need wrapper to generate this (not raw pesummary call).. Not now.
if opts.archive_pesummary_label:
    os.mkdir("pesummary")
    rundir = base_dir+"/"+dirname_run
    if opts.add_extrinsic:
        samplestr = " --samples " + rundir +"/extrinsic_posterior_samples.dat "
    else:
        samplestr = " --samples " + rundir + "/posterior_samples-$(macroiteration).dat "
    labelstr = " --labels {} ".format(opts.archive_pesummary_label)
    configstr=""
    if opts.use_ini:
        configstr = " -c " +opts.use_ini
    approxstr = " -a "+opts.approx
    psdstr = ""
    plot_args = "--v --gw --webdir {}/pesummary".format(rundir)+ opts.archive_pesummary_event_label+samplestr+labelstr+approxstr+configstr+psdstr
    with open("args_plot.txt",'w') as f:
        f.write(plot_args)

# Overwrite iteration number
if opts.internal_force_iterations:
    n_iterations = opts.internal_force_iterations

# Overwrite grid if needed
if not (opts.manual_initial_grid is None):
    if opts.manual_initial_grid_supplements:
        cmd_add = '{}ligolw_add {} proposed-grid.xml.gz --output tmp.xml.gz'.format(ligolw_prefix,opts.manual_initial_grid)
        os.system(cmd_add)
        shutil.copyfile('tmp.xml.gz', "proposed-grid.xml.gz")
    else:
        shutil.copyfile(opts.manual_initial_grid, "proposed-grid.xml.gz")

# override npts_it if needed
if opts.internal_n_evaluations_per_iteration:
    npts_it = opts.internal_n_evaluations_per_iteration

# Build DAG
cip_mem  = 30000
ile_mem = opts.internal_ile_request_memory
n_jobs_per_worker=opts.ile_jobs_per_worker
if opts.cip_fit_method == 'rf':
    cip_mem = 15000  # more typical for long-duration single-worker runs
if opts.cip_fit_method =='quadratic' or opts.cip_fit_method =='polynomial':  # much lower memory requirement
    cip_mem = 4000
if opts.internal_cip_request_memory:
    cip_mem = opts.internal_cip_request_memory
cepp = "create_event_parameter_pipeline_BasicIteration"
if opts.use_subdags:
    cepp = "create_event_parameter_pipeline_AlternateIteration"
cmd =cepp+ "  --ile-n-events-to-analyze {} --input-grid proposed-grid.xml.gz --ile-exe  `which integrate_likelihood_extrinsic_batchmode`   --ile-args `pwd`/args_ile.txt --cip-args-list args_cip_list.txt --test-args args_test.txt --request-memory-CIP {} --request-memory-ILE {} --n-samples-per-job ".format(n_jobs_per_worker,cip_mem,ile_mem) + str(npts_it) + " --working-directory `pwd` --n-iterations " + str(n_iterations) + " --n-iterations-subdag-max {} ".format(opts.internal_n_iterations_subdag_max) + "  --n-copies {} ".format(opts.ile_copies) + "   --ile-retries "+ str(opts.ile_retries) + " --general-retries " + str(opts.general_retries)
if opts.assume_matter or opts.assume_eccentric:
    cmd +=  " --convert-args `pwd`/helper_convert_args.txt "
if not(opts.ile_runtime_max_minutes is None):
    cmd += " --ile-runtime-max-minutes {} ".format(opts.ile_runtime_max_minutes)
if not(opts.internal_use_amr) or opts.internal_use_amr_puff:
    if opts.internal_puff_mu_random_transverse:
        cmd += " --puff-exe `which util_ParameterPuffball.py` --puff-cadence 1 --puff-max-it {} --puff-args-list `pwd`/args_puff_list.txt ".format(puff_max_it)
    else:
        cmd+= " --puff-exe `which util_ParameterPuffball.py` --puff-cadence 1 --puff-max-it " + str(puff_max_it)+ " --puff-args `pwd`/args_puff.txt "
if opts.assume_eccentric:
    cmd += " --use-eccentricity "
    if opts.sample_eccentricity_squared:
        cmd += " --use-eccentricity-squared-sampling "
    if opts.sample_eccentricity_ln:
        cmd += " --use-eccentricity-ln-sampling "
    if opts.use_meanPerAno:
        cmd += " --use-meanPerAno "
if (opts.calibration_reweighting_adaptive and opts.calibration_reweighting_osg
        and opts.bilby_pickle_file):
    directory = opts.calibration_reweighting_envelope_directory
    envelopes = [f"{ifo}.txt" for ifo in event_dict["IFOs"]]
    for envelope in envelopes:
        if not os.path.isfile(os.path.join(directory, envelope)):
            parser.error(f"Adaptive OSG calibration envelope is missing: {envelope} in {directory}")
    os.makedirs("cal_envelopes", exist_ok=True)
    for envelope in envelopes:
        shutil.copyfile(os.path.join(directory, envelope), os.path.join("cal_envelopes", envelope))

if opts.calibration_reweighting and (not opts.bilby_pickle_file):
    cmd += " --calibration-reweighting --calibration-reweighting-exe `which calibration_reweighting.py` --bilby-ini-file {} --bilby-pickle-exe `which bilby_pipe_generation` ".format(str(opts.bilby_ini_file))
    if opts.calibration_reweighting_count:
        cmd+= " --calibration-reweighting-count {} ".format(opts.calibration_reweighting_count)
    if opts.calibration_reweighting_batchsize:
        cmd += " --calibration-reweighting-batchsize {} ".format(opts.calibration_reweighting_batchsize)
    if opts.calibration_reweighting_extra_args:
        cmd += " --calibration-reweighting-extra-args '{}' ".format(opts.calibration_reweighting_extra_args)
    if opts.calibration_reweighting_osg:
        cmd += " --calibration-reweighting-osg "
        opts.calibration_reweighting_initial_extra_args += " --use_local_cal_files "
    if opts.calibration_reweighting_initial_extra_args:
        cmd += " --calibration-reweighting-initial-extra-args {} ".format(shlex.quote(opts.calibration_reweighting_initial_extra_args))
elif opts.calibration_reweighting and opts.bilby_pickle_file:
    cmd += " --calibration-reweighting --calibration-reweighting-exe `which calibration_reweighting.py` --bilby-pickle-file {} ".format(str(opts.bilby_pickle_file))
    if opts.calibration_reweighting_count:
        cmd+= " --calibration-reweighting-count {} ".format(opts.calibration_reweighting_count)
    if opts.calibration_reweighting_adaptive and opts.calibration_reweighting_batchsize:
        cmd += " --calibration-reweighting-batchsize {} ".format(opts.calibration_reweighting_batchsize)
    if opts.calibration_reweighting_extra_args:
        cmd += " --calibration-reweighting-extra-args '{}' ".format(opts.calibration_reweighting_extra_args)
    if opts.calibration_reweighting_osg:
        cmd += " --calibration-reweighting-osg "
        opts.calibration_reweighting_initial_extra_args += " --use_local_cal_files "
    if opts.calibration_reweighting_initial_extra_args:
        cmd += " --calibration-reweighting-initial-extra-args {} ".format(shlex.quote(opts.calibration_reweighting_initial_extra_args))
if opts.internal_tabular_eos_file:
    cmd += " --use-tabular-eos-file "
if opts.distance_reweighting:
    cmd += " --comov-distance-reweighting --comov-distance-reweighting-exe `which make_uni_comov_skymap.py` --convert-ascii2h5-exe `which convert_output_format_ascii2h5.py` "
if opts.use_gauss_early:
    cmd += " --cip-exe-G `which util_ConstructIntrinsicPosterior_GaussianResampling.py ` "
if opts.internal_use_amr:
    print(" AMR prototype: Using hardcoded aligned-spin settings, assembling grid, requires coinc!")
    cmd += " --cip-exe `which util_AMRGrid.py ` "
    coinc_file = "coinc.xml"
    if not(os.path.exists("coinc.xml")) and not(opts.use_coinc):
        # re-download coinc if not already present
        cmd_event = gracedb_exe + download_request + opts.gracedb_id  + " coinc.xml"
        if not(opts.use_legacy_gracedb):
            cmd_event += " > coinc.xml "
        os.system(cmd_event)
        cmd_fix_ilwdchar = "{}ligolw_no_ilwdchar coinc.xml"; os.system(ligolw_prefix,cmd_fix_ilwdchar) # sigh, need to make sure we are compatible
    elif opts.use_coinc:
        coinc_file = opts.use_coinc
    event_dict = retrieve_event_from_coinc(coinc_file)
    if opts.internal_use_amr_bank:
        with open("toy.ini","w") as f:
            f.write("""
[General]

#The name of the directory you want results output to
output_parent_directory=output

[GridRefine]
no-exact-match=
distance-coordinates=mchirp_eta
overlap-thresh=0.99
verbose=
intrinsic-param=[mass1,mass2]

[InitialGridOnly]
overlap-threshold = 0.4
points-per-side=8
""")
        cmd_amr_init = "util_GridSubsetOfTemplateBank.py --use-ini {}  --use-bank {} --mass1 {} --mass2 {}  ".format("toy.ini",opts.internal_use_amr_bank,event_dict["m1"],event_dict["m2"]) #,event_dict["s1z"],event_dict["s2z"])  # --s1z {} --s2z {}
        if opts.assume_nospin:
            cmd_amr_init += " --assume-nospin "
        print(" INIT ",cmd_amr_init)
        os.system(cmd_amr_init)
        shutil.copyfile("intrinsic_grid_iteration_0.xml.gz", "proposed-grid.xml.gz")  # Actually put the grid in the right place
    else:
        # don't use bank files, instead use manually-prescribed mc, eta, spin range. SHOULD FIX TO BE TIGHTER
        mc_min,mc_max = lalsimutils.guess_mc_range(event_dict,force_mc_range=opts.force_mc_range)
        amr_coord_dist  = "mchirp_eta"
        if opts.internal_use_aligned_phase_coordinates:
            amr_coord_dist = "mu1_mu2_q_s2z"
        cmd_amr_init = "util_AMRGrid.py --mc-min {} --mc-max {} --distance-coordinates {} --initial-region mchirp={},{} --initial-region {}={} --initial-region spin1z=-0.8,0.8  --points-per-side 8 --fname-output-samples proposed-grid  --setup intrinsic_grid_all_iterations   ".format(mc_min,mc_max,amr_coord_dist,mc_min,mc_max,amr_q_coord,amr_q_coord_range)
        if not(opts.assume_lowlatency_tradeoffs):
            cmd_amr_init += "  --initial-region spin2z=-0.8,0.8  " # for lowlatency tradeoffs, drop spin2 as superfluous
        print(" INIT ", cmd_amr_init)
        os.system(cmd_amr_init)
    
if opts.external_fetch_native_from:
    import json
    # Write json file 
    fetch_dict = {}
    fetch_dict['method'] = 'native'
    fetch_dict['source'] = opts.external_fetch_native_from
    fetch_dict['n_max'] = 1000  # should tune this to grid structure needs; 1000 is probably safe; not yet implemented
    with open("my_dict.json",'w') as f:
        json.dump(fetch_dict,f)
    with open("fetch_args.txt",'w') as f:
        f.write("  --input-json {}/my_dict.json ".format(base_dir + "/"+ dirname_run))
    # Add command linke arguments
    cmd += " --fetch-ext-grid-exe `which util_FetchExternalGrid.py`  --fetch-ext-grid-args `pwd`/fetch_args.txt "
if not(opts.ile_no_gpu):
    cmd +=" --request-gpu-ILE "
if opts.ile_xpu:
    cmd += " --request-xpu-ILE "
if opts.add_extrinsic:
    cmd += " --last-iteration-extrinsic --last-iteration-extrinsic-nsamples {} ".format(opts.n_output_samples_last)
    if opts.internal_last_iteration_extrinsic_samples_per_ile:
        cmd += " --last-iteration-extrinsic-samples-per-ile {}".format(opts.internal_last_iteration_extrinsic_samples_per_ile)
    if opts.internal_last_iteration_extrinsic_samples_per_ile_internal:
        cmd += " --last-iteration-extrinsic-samples-per-ile-internal {}".format(opts.internal_last_iteration_extrinsic_samples_per_ile_internal)        
    if opts.add_extrinsic_time_resampling:
        cmd+= " --last-iteration-extrinsic-time-resampling "
if opts.batch_extrinsic:
    cmd += " --last-iteration-extrinsic-batched-convert "
if opts.internal_ile_request_disk:
    cmd += " --ile-request-disk {} ".format(opts.internal_ile_request_disk)
if opts.internal_cip_request_disk:
    cmd += " --cip-request-disk {} ".format(opts.internal_ile_request_disk)
if opts.internal_general_request_disk:
    cmd += " --general-request-disk {} ".format(opts.internal_general_request_disk)
if opts.use_ile_subdags:
    cmd += " --ile-group-subdag "
if opts.cip_explode_jobs_dag:  # note name does not match name used in next level below ! Beware!
    cmd += " --cip-explode-jobs-subdag --cip-explode-jobs-dag --cip-explode-jobs 2 "  
if opts.cip_explode_jobs:
   cmd+= " --cip-explode-jobs  " + str(opts.cip_explode_jobs) + " --cip-explode-jobs-dag "  # use dag workers
   if opts.cip_fit_method and not(opts.cip_fit_method == 'gp'):
       # if we are not using default GP fit, so all fit instances are equal
       cmd += " --cip-explode-jobs-flat "  
   if opts.cip_explode_jobs_last:
       cmd += " --cip-explode-jobs-last {} ".format(opts.cip_explode_jobs_last)
# With --last-iteration-extrinsic the builder sets the final CIP workers' --n-eff itself,
# after the CIP line, so the final-group overrides must reach it too.
if opts.internal_cip_neff_internal_last is not None:
    cmd += " --cip-n-eff-last {} ".format(opts.internal_cip_neff_internal_last)
if opts.internal_cip_neff_lower_bound is not None:
    cmd += " --cip-n-eff-last-lower-bound {} ".format(opts.internal_cip_neff_lower_bound)
if opts.make_bw_psds:
    cmd+= " --use-bw-psd --bw-exe `which BayesWave` --bw-post-exe `which BayesWavePost` "
if opts.use_osg:
    cmd += " --use-osg --use-singularity  --cache-file local.cache  "   # run on the OSG, make sure to get frames (rather than try to transfer them).  Note with CVMFS frames we need to provide the cache, but that SHOULD be added to the arg list by the helper already.  However, the argument is needed to avoid failure.
    if opts.use_osg_cip:
        cmd += " --use-osg-cip "
    if not(opts.use_osg_file_transfer):
        cmd += " --use-cvmfs-frames "
    elif opts.internal_truncate_files_for_osg_file_transfer:
#        os.system("echo ../frames_dir >> helper_transfer_files.txt")
        cmd += " --frames-dir `pwd`/frames_dir "
    elif opts.use_osg_file_transfer:
        cmd += " --frames-dir `pwd`/frames_dir "  # assume this will be built by the end user for us, for now
    cmd+= " --transfer-file-list  "+base_dir+"/"+dirname_run+"/helper_transfer_files.txt"
elif opts.ile_additional_files_to_transfer:
    # also transfer files if we request by hand!
    cmd+= " --transfer-file-list  "+base_dir+"/"+dirname_run+"/helper_transfer_files.txt"
if opts.internal_use_oauth_files:
    cmd += " --use-oauth-files {} ".format(opts.internal_use_oauth_files)
if opts.condor_local_nonworker:
    cmd += " --condor-local-nonworker "
if opts.condor_nogrid_nonworker:
    cmd += " --condor-nogrid-nonworker "
if opts.use_osg_simple_requirements:
    cmd += " --use-osg-simple-reqirements "
if opts.archive_pesummary_label:
#    cmd += " --plot-exe `which summarypages` --plot-args  args_plot.txt "
    cmd += " --plot-exe summarypages --plot-args  args_plot.txt "
# Horribly annoying XPHM/XO4a fix because ChooseFDWaveform called.  Seems to be UNIVERSAL for the approximant name, but only if precessing
if opts.internal_mitigate_fd_J_frame == 'rotate' and (opts.approx == 'IMRPhenomXPHM' or 'XO4a' in opts.approx) and opts.assume_precessing:
    cmd += " --frame-rotation "
#if opts.internal_mitigate_fd_J_frame =="L_frame" and not(opts.manual_extra_ile_args) and not(opts.use_gwsignal):
#    cmd +=" --calibration-reweighting-initial-extra-args='--internal-waveform-fd-L-frame' "
if opts.calibration_reweighting:
    my_extra_string = ''
    if opts.use_gwsignal:
        my_extra_string = ' --use-gwsignal '
    if opts.assume_eccentric:
        my_extra_string += " --use-eccentricity "
    if opts.manual_extra_ile_args:
         print(" calmarg: Parsing  ", opts.manual_extra_ile_args)
         # Preserve shell argument boundaries, including nested dictionaries
         # whose string values contain '--', apostrophes or double quotes.
         my_parser = argparse.ArgumentParser()
         my_parser.add_argument("--use-gwsignal", action='store_true')
         my_parser.add_argument("--gwsignal-mode-conditioning", choices=("legacy", "native"), default="legacy")
         my_parser.add_argument("--use-gwsignal-lmax-nyquist", type=int, default=None)
         my_parser.add_argument("--internal-waveform-fd-L-frame", action='store_true')
         my_parser.add_argument("--internal-waveform-fd-no-condition", action='store_true')
         my_parser.add_argument("--internal-waveform-extra-lalsuite-args", type=str, default=None)
         my_parser.add_argument("--internal-waveform-extra-kwargs", type=str, default=None)
         my_opts, unknown_opts = my_parser.parse_known_args(shlex.split(opts.manual_extra_ile_args))
         print(' calmarg: parsed args ', my_opts, " and others ", unknown_opts)
         effective_gwsignal = opts.use_gwsignal or my_opts.use_gwsignal
         if my_opts.use_gwsignal and not opts.use_gwsignal:
             my_extra_string += ' --use-gwsignal '
         if my_opts.internal_waveform_fd_L_frame:
             my_extra_string += ' --internal-waveform-fd-L-frame '
         if my_opts.internal_waveform_fd_no_condition:
             my_extra_string += ' --internal-waveform-fd-no-condition '
         if effective_gwsignal and my_opts.internal_waveform_extra_lalsuite_args is not None:
             my_parser.error("--internal-waveform-extra-lalsuite-args cannot be used with --use-gwsignal; "
                             "use --internal-waveform-extra-kwargs for GWSignal backend options")
         my_extra_args = {}
         if my_opts.gwsignal_mode_conditioning == "native" and not effective_gwsignal:
             my_parser.error("--gwsignal-mode-conditioning native requires --use-gwsignal")
         if my_opts.gwsignal_mode_conditioning == 'native' and my_opts.internal_waveform_fd_no_condition:
             my_parser.error('--gwsignal-mode-conditioning native conflicts with --internal-waveform-fd-no-condition')
         if effective_gwsignal:
             my_extra_args['gwsignal_mode_conditioning'] = my_opts.gwsignal_mode_conditioning
         gwsignal_lmax_nyquist = my_opts.use_gwsignal_lmax_nyquist
         if gwsignal_lmax_nyquist is not None and not effective_gwsignal:
             # ILE does not select GWSignal merely because lmax was set.
             # Keep the option in native wrapper kwargs to match that route.
             my_extra_args['lmax_nyquist'] = gwsignal_lmax_nyquist
         if my_opts.internal_waveform_extra_lalsuite_args:
             my_arg_dict = eval(my_opts.internal_waveform_extra_lalsuite_args)
             if isinstance(my_arg_dict, str):
                 my_arg_dict = eval(my_arg_dict)
             if not isinstance(my_arg_dict, dict):
                 raise TypeError("--internal-waveform-extra-lalsuite-args must be a dictionary")
             my_extra_args['extra_waveform_args'] = my_arg_dict
         if my_opts.internal_waveform_extra_kwargs:
             my_arg_dict = eval(my_opts.internal_waveform_extra_kwargs)
             if isinstance(my_arg_dict, str):
                 my_arg_dict = eval(my_arg_dict)
             if not isinstance(my_arg_dict, dict):
                 raise TypeError("--internal-waveform-extra-kwargs must be a dictionary")
             if effective_gwsignal:
                 my_extra_args['gwsignal_extra_kwargs'] = my_arg_dict
                 # Also pass lmax_nyquist as the dedicated flag, as before: calibration
                 # containers older than gwsignal_extra_kwargs read only that flag.
                 # The dictionary value wins, as it does in ILE.
                 if 'lmax_nyquist' in my_arg_dict:
                     gwsignal_lmax_nyquist = my_arg_dict['lmax_nyquist']
             else:
                 my_extra_args.update(my_arg_dict)
         if gwsignal_lmax_nyquist is not None and effective_gwsignal:
             my_extra_string += ' --use-gwsignal-lmax-nyquist {} '.format(gwsignal_lmax_nyquist)
         if my_extra_args:
             my_extra_string += ' --extra-waveform-kwargs {} '.format(shlex.quote(repr(my_extra_args)))
#         my_extra_string += ' ' + opts.manual_extra_ile_args + ' '
    if opts.use_ini:
        fref = unsafe_config_get(config,['engine','fref'])
        my_extra_string += ' --fref {} '.format(fref)
    if (opts.internal_mitigate_fd_J_frame =="L_frame"):
        my_extra_string += ' --internal-waveform-fd-L-frame '
    if opts.calibration_reweighting_adaptive:
        my_extra_string += " --adaptive-calibration "
    if opts.calibration_reweighting_initial_extra_args:
        my_extra_string+= ' {} '.format(opts.calibration_reweighting_initial_extra_args) # make sure to add spaces/padding
    if opts.calibration_reweighting_adaptive and opts.calibration_reweighting_batchsize:
        my_extra_string += f" --adaptive-expected-count {int(opts.n_output_samples_last)} "
    cmd += " --calibration-reweighting-initial-extra-args={} ".format(shlex.quote('  ' + my_extra_string))
#if opts.internal_mitigate_fd_J_frame =="L_frame" and opts.use_gwsignal and not(opts.manual_extra_ile_args):
#    cmd +=" --calibration-reweighting-initial-extra-args='--internal-waveform-fd-L-frame --use-gwsignal' "
if opts.condor_local_nonworker_igwn_prefix:
    cmd += " --condor-local-nonworker-igwn-prefix "

# The cropper owns cache publication; worker-local relativization belongs to
# ile_pre.sh. Never rewrite the source cache before frame staging succeeds.

if not(ile_condor_commands is None):
    # create file
    with open("ile_condor_commands.txt", 'w') as f:
        for key, val in ile_condor_commands:
            f.write(key+ '  ' + val + '\n')
    cmd += " --ile-condor-commands `pwd`/ile_condor_commands.txt "

# Stage and validate frames before emitting jobs. args_ile.txt already holds
# the native worker channels/times, so no submit-file parsing or repair is needed.
if opts.use_osg_file_transfer and opts.internal_truncate_files_for_osg_file_transfer:
    if opts.fake_data_cache:
        shutil.copyfile(opts.fake_data_cache, "local.cache")
    subprocess.run(["util_ForOSG_MakeTruncatedLocalFramesDir.sh", "."], check=True)
    if 'RIFT_TRUNCATE_CHECK' in os.environ:
        frames = [name for name in os.listdir('frames_dir') if name.endswith('.gwf')]
        if len(frames) < len(event_dict["IFOs"]):
            raise RuntimeError("Pipeline build failure: Problem generating truncated frames for OSG")

if opts.ledger_run:
    from RIFT.ledger import rundir as _ledger_rundir
    _ile_name = getattr(opts, "ile_exe", None) or "integrate_likelihood_extrinsic_batchmode"
    _ile_exe = shutil.which(_ile_name) or _ile_name
    _ledger_mem = int(opts.internal_ile_request_memory or 4096)
    _ledger_disk = opts.internal_ile_request_disk or opts.internal_general_request_disk or "8G"
    _osg_pools = (os.environ.get("RIFT_LEDGER_OSG_POOLS")
                  or ("IGWN" if (opts.use_osg and not opts.use_osg_public and os.environ.get("LIGO_ACCOUNTING")) else None))
    _ledger_rundir.write_basic_ledger_workflow(
        os.getcwd(),
        ile_args_file="args_ile.txt",
        prior_args_file="args_cip_list.txt",
        ile_exe=_ile_exe,
        pilots=int(opts.ledger_run_pilots),
        raw_args=opts.ledger_run_args,
        add_extrinsic=bool(opts.add_extrinsic),
        use_osg=bool(opts.use_osg),
        request_memory=_ledger_mem,
        request_disk=_ledger_disk,
        request_gpu=not opts.ile_no_gpu,
        retries=int(getattr(opts, "general_retries", 3) or 3),
        grid_template=None,
        singularity_image=os.environ.get("SINGULARITY_RIFT_IMAGE"),
        accounting_group=os.environ.get("LIGO_ACCOUNTING"),
        accounting_group_user=os.environ.get("LIGO_USER_NAME"),
        pools=_osg_pools,
        flock_local=(False if _osg_pools == "IGWN" else None),
    )
else:
    print(cmd)
    os.system(cmd)

if opts.internal_ile_check_good_enough:
    # Populate 'ile_check_good_enough' through all subdirectories
    cmd_enough = r"find . -name 'iter*ile' -type d -exec touch {}/ile_good_enough \; "
    os.system(cmd)


## RUNMON
try:
    from runmonitor import store_tools as sto
    if opts.use_ini != None: # making an assumption that opts.use_ini corresponds to prod_O3b file structures, and that opts.use_ini == None corresponds to standard setup with opts.gracedb_id passed. Maybe not a robust assumptio
        level = 2
        event = os.getcwd.split("/")[-2].split("_")[0]
    else:
        level = 1
        event = opts.gracedb_id
    sto.store(event,level)
except Exception as fail:
    print(fail)
    print("Unable to initialize run monitoring automatically. If you wish to use this feature please do so manually")
