#! /usr/bin/env python
"""
Author: Ethan Payne (ethan.payne@ligo.org)

Calibration marginalization of any generic set of samples. Note that this needs to be used within reason.
The calibration marginalization generates N_ifo matrices of size N_freq_bins by N_calibration_curves.
This can be very memory intensive.

We assume that the likelihood required is only the GWTransientLikelihood with and without calibration marginalization.
No other marginalizations are included. The calibration marginalized likelihood can work with both distance and phase
marginalization if desired.

Also note that the rejection sampling used can be quite lossy - even though it does not significantly change the
posterior distribution.

Inputs
------
posterior_sample_file: Bilby result .json or .dat file
    Either a Bilby result file or a .dat file with headers. Contains the posterior samples of the distribution to be
    used in the reweighting calculation.
data_dump_file: .pickle file
    File produced from bilby_pipe_generation config.ini. This gives an easy way to import in all the required data, and
    in the case of bilby_pipe runs, ensure the same data is used between the original PE and the reweighting.
number_of_calibration_curves: int
    Number of draws of the calibration model which we marginalize over.
    Default: 100.
reevaluate_likelihood: bool
    Sets whether we want to also reevaluate the likelihood without calibration uncertainty. This can ensure that the
    likelihood definitions are consistent (i.e. log_likelihood or log_likelihood - log_noise_evidence).
    Default: True

Output
------
reweighted_posterior_samples.dat:
    Data file with the rejection sampled posterior samples from the supplied posterior file
weights.dat:
    File with the weight for each sample in the supplied posterior file. This allows the user to plot results using the
    the weights as opposed to the rejection sampling posterior samples.
"""

import inspect
import os
import sys

import argparse
import ast
from copy import deepcopy, copy

import numpy as np
import pandas as pd
import pickle

import bilby
import bilby_pipe

import h5py

# So I can import the RIFT source while not making this some setup.py-able package
# TODO this should not be a hardcoded path!

import RIFT.calmarg.rift_source as rift_source
from RIFT.calmarg.calibration import correction_type_for_ifo, dump_spline_priors, rift_log_prior

from  bilby.core.utils import logger


# Alternate implementation of bilby.core.result.reweight
#   - we are using draws, not the prior!
#   - sometimes we get delta-function defailt cal priors, so we get infinities//nan
def alt_reweight(result, label=None, new_likelihood=None, new_prior=None,
             old_likelihood=None, old_prior=None, conversion_function=None, npool=1,
             verbose_output=False, resume_file=None, n_checkpoint=5000,
             use_nested_samples=False):
    """ Reweight a result to a new likelihood/prior using rejection sampling

    Parameters
    ==========
    label: str, optional
        An updated label to apply to the result object
    new_likelihood: bilby.core.likelood.Likelihood, (optional)
        If given, the new likelihood to reweight too. If not given, likelihood
        reweighting is not applied
    new_prior: bilby.core.prior.PriorDict, (optional)
        If given, the new prior to reweight too. If not given, prior
        reweighting is not applied
    old_likelihood: bilby.core.likelihood.Likelihood, (optional)
        If given, calculate the old likelihoods from this object. If not given,
        the values stored in the posterior are used.
    old_prior: bilby.core.prior.PriorDict, (optional)
        If given, calculate the old prior from this object. If not given,
        the values stored in the posterior are used.
    conversion_function: function, optional
        Function which adds in extra parameters to the data frame,
        should take the data_frame, likelihood and prior as arguments.
    npool: int, optional
        Number of threads with which to execute the conversion function
    verbose_output: bool, optional
        Flag determining whether the weight array and associated prior and
        likelihood evaluations are output as well as the result file
    resume_file: string, optional
        filepath for the resume file which stores the weights
    n_checkpoint: int, optional
        Number of samples to reweight before writing a resume file
    use_nested_samples: bool, optional
        If true reweight the nested samples instead. This can greatly improve reweighting efficiency, especially if the
        target distribution has support beyond the proposal posterior distribution.

    Returns
    =======
    result: bilby.core.result.Result
        A copy of the result object with a reweighted posterior
    new_log_likelihood_array: array, optional (if verbose_output=True)
        An array of the natural-log likelihoods from the new likelihood
    new_log_prior_array: array, optional (if verbose_output=True)
        An array of the natural-log priors from the new likelihood
    old_log_likelihood_array: array, optional (if verbose_output=True)
        An array of the natural-log likelihoods from the old likelihood
    old_log_prior_array: array, optional (if verbose_output=True)
        An array of the natural-log priors from the old likelihood

    """
    from scipy.special import logsumexp

    result = copy(result)

    if use_nested_samples:
        result.posterior = result.nested_samples

    nposterior = len(result.posterior)
    logger.info("Reweighting posterior with {} samples".format(nposterior))

    ln_weights, new_log_likelihood_array, new_log_prior_array, old_log_likelihood_array, old_log_prior_array =\
        bilby.core.result.get_weights_for_reweighting(
            result, new_likelihood=new_likelihood, new_prior=new_prior,
            old_likelihood=old_likelihood, old_prior=old_prior,
            resume_file=resume_file, n_checkpoint=n_checkpoint, npool=npool)

    # ONLY USING LIKEILHOOD: we are NOT changing priors, just using cal draws
    
    ln_weights = new_log_likelihood_array - old_log_likelihood_array

    weights = np.exp(ln_weights)

    # Overwrite the likelihood and prior evaluations
    result.posterior["log_likelihood"] = new_log_likelihood_array
    result.posterior["log_prior"] = new_log_prior_array

    result.posterior = bilby.core.result.rejection_sample(result.posterior, weights=weights)
    result.posterior = result.posterior.reset_index(drop=True)
    logger.info("Rejection sampling resulted in {} samples".format(len(result.posterior)))
    result.meta_data["reweighted_using_rejection_sampling"] = True

    if use_nested_samples:
        result.log_evidence += np.log(np.sum(weights))
    else:
        result.log_evidence += logsumexp(ln_weights) - np.log(nposterior)

    if new_prior is not None:
        for key, prior in new_prior.items():
            result.priors[key] = prior

    if conversion_function is not None:
        data_frame = result.posterior
        if "npool" in inspect.signature(conversion_function).parameters:
            data_frame = conversion_function(data_frame, new_likelihood, new_prior, npool=npool)
        else:
            data_frame = conversion_function(data_frame, new_likelihood, new_prior)
        result.posterior = data_frame

    if label:
        result.label = label
    else:
        result.label += "_reweighted"

    if verbose_output:
        return result, weights, new_log_likelihood_array, \
            new_log_prior_array, old_log_likelihood_array, old_log_prior_array
    else:
        return result



parser = argparse.ArgumentParser(description='calibration marginalization via reweighting of posterior samples')
parser.add(
    "--dump_cal_realization", action='store_true',
    help="Dumps output file (in same location as weights) ")
parser.add(
    "--use_local_cal_files", action='store_true',
    help="Assume cal files have been transferred to the current working directory, without name conflicts!")
parser.add(
    "--posterior_sample_file", default=None,
    help="Bilby result file or text file with posterior samples to reweight")
parser.add(
    "--data_dump_file", default=None,
    help="Bilby pipe data_dump file. This stores all the relevant data for PE")
parser.add(
    "--waveform_approximant", default=None,
    help="Approximant. Override what is in the pickle file (as expected if running across settings)")
parser.add(
    "--number_of_calibration_curves", type=int, default=1000,
    help="Number of calibration curve realizations to use to reweight samples.")
parser.add(
    "--time_marginalization", type=bool, default=False,
    help="Uses time maginalization when evaluating the likelihoods. Defaults to False")
parser.add(
    "--phase_marginalization", type=bool, default=False,
    help="Uses phase maginalization when evaluating the likelihoods. Defaults to False")
parser.add(
    "--reevaluate_likelihood", type=bool, default=True,
    help="Reevaluates the likelihood of the given samples using the likelihood from the data_dump.")
parser.add(
    "--use_nested_samples", type=bool, default=False,
    help="Use nested samples with their weights to generate the samples. This significantly improves efficiency.")
parser.add(
    "--data-integration-window-half", default=None, type=float,
    help="Half-Interval over which the time marginalization is undertaken")
parser.add(
    "--use_rift_samples", type=bool, default=False,
    help="Use the RIFT waveform and phase conventions. For JSON batches, also pass "
         "--use-rift-samples to combine_weights_and_rejection_sample.py.")
parser.add(
    "--h_method", type=str, default='hlmoft',
    help="For RIFT, uses two different options for h(t) reconstruction ")
parser.add("--extra-waveform-kwargs",type=str,default=None,help="Generic mechanism to pass other arguments")
parser.add("--internal-waveform-fd-L-frame",action='store_true',help='If true, passes extra_waveform_kwargs = {fd_L_frame=True} to lalsimutils hlmoft. Impacts outputs of ChooseFDWaveform calls only.')
parser.add("--internal-waveform-fd-no-condition",action='store_true',help='If true, adds extra_waveform_kwargs = {no_condition=True} to lalsimutils hlmoft. Impacts outputs of ChooseFDWaveform calls only. Provided to enable controlled tests of conditioning impact on PE')
parser.add("--use-gwsignal",default=False,action='store_true',help='Use gwsignal. In this case the approx name is passed as a string to the lalsimulation.gwsignal interface')
parser.add("--use-eccentricity",default=False,action='store_true',help='Use for eccentricity and mean anomali. Currently can only use with Rossellas repo of bilby: https://git.ligo.org/rossella.gamba/bilby. Once merge into master, can get rid of this option.')
parser.add("--use-gwsignal-lmax-nyquist",default=None,type=int,help='Passes lmax_nyquist integer to the gwsignal waveform interface')
parser.add("--fmin", default=None, type=float)
parser.add("--fref", default=None, type=float)
parser.add("--l-max", default=4, type=int)
parser.add("--start_index", default=None, type=int)
parser.add("--end_index", default=None, type=int)
parser.add("--internal-use-normal-reweight", default=None, type=float)
parser.add("--internal-use-common-cal-draws", action='store_true',help="By default, the code will use a different set of draws for each 'start_index', to avoid collisions accessing the same h5 file")
parser.add("--adaptive-calibration", action="store_true",
           help="Fit an independent calibration proposal on a small pilot subset.")
parser.add("--adaptive-expected-count", type=int,
           help="Clip adaptive batches to the number of source rows requested by the DAG.")
parser.add("--adaptive-calibration-seed", type=int, default=0)
parser.add("--adaptive-calibration-pilot-points", type=int, default=4)
parser.add("--adaptive-calibration-pilot-curves", type=int, default=2000)
args = parser.parse_args()

if args.data_integration_window_half is None:
    args.data_integration_window_half = 0.0 if args.adaptive_calibration else 0.1

if args.adaptive_calibration:
    import lal
    import lalsimulation
    import scipy
    from RIFT.calmarg import postprocess

    if args.data_integration_window_half or args.time_marginalization:
        parser.error("Adaptive calibration evaluates the input source times without time marginalization.")
    if not args.reevaluate_likelihood or args.internal_use_normal_reweight or args.use_nested_samples:
        parser.error("Adaptive calibration requires native likelihood reevaluation on posterior samples.")
    if args.internal_use_common_cal_draws:
        parser.error("Adaptive calibration generates its own independent pilot and evaluation draws.")
    if (args.adaptive_calibration_seed < 0 or args.adaptive_calibration_pilot_points < 1
            or args.adaptive_calibration_pilot_curves < 2 or args.number_of_calibration_curves < 1):
        parser.error("Adaptive calibration requires a nonnegative seed and positive draw and pilot counts.")
    if ((args.start_index is not None and args.start_index < 0)
            or (args.end_index is not None and args.end_index <= (args.start_index or 0))):
        parser.error("Adaptive calibration requires a nonempty nonnegative source row range.")


with open(args.data_dump_file, "rb") as data_file:
    data = pickle.load(data_file)

start_index = args.start_index
end_index = args.end_index
if args.adaptive_calibration and args.adaptive_expected_count is not None:
    if start_index is None or end_index is None or args.adaptive_expected_count < 1:
        parser.error("--adaptive-expected-count requires a positive count and an adaptive batch range.")
    end_index = min(end_index, args.adaptive_expected_count)
    if start_index >= end_index:
        print("Stopping: no work beyond the requested source count")
        sys.exit(0)

key_swap_dict = None
key_swap_dict_backwards = None
placeholder_prior = False

outdir = os.path.dirname(os.path.abspath(args.posterior_sample_file))
# make IMMEDIATELY, so we don't get held when evicted for OSG operation
os.makedirs(f'{outdir}/weight_files/', exist_ok=True)

result=None # scoping requirement
# read in the posterior samples for reweighting
rift_time_samples=None # save b/c bilby somehow distorts them?
if args.posterior_sample_file.split(".")[-1] == 'json':
    result = bilby.core.result.read_in_result(args.posterior_sample_file)
    if start_index is not None:
        if start_index >= len(result.posterior):
            print(" Stopping : no work after end of file")
            sys.exit(0)  # no work needed, stop
    if end_index is not None:
        if end_index > len(result.posterior):
            end_index = len(result.posterior)
    result.posterior = result.posterior.iloc[start_index:end_index].reset_index(drop=True)
    if args.use_rift_samples and 'geocent_time' in result.posterior:
        rift_time_samples = result.posterior['geocent_time'].to_numpy(copy=True)
elif (args.posterior_sample_file.split(".")[-1] == 'txt') or (args.posterior_sample_file.split(".")[-1] == 'dat'):
    result = bilby.core.result.Result()
    result.posterior = pd.DataFrame(np.genfromtxt(args.posterior_sample_file, names=True, ndmin=1))
    if args.use_rift_samples:
        log_prior = rift_log_prior(result.posterior['p'], result.posterior['ps'])
        placeholder_prior = log_prior is None
        # Bilby subtracts identical prior terms for likelihood-only reweighting.
        result.posterior['p'] = 0.0 if placeholder_prior else log_prior
    if start_index is not None:
        if start_index >= len(result.posterior):
            print(" Stopping : no work after end of file")
            sys.exit(0)  # no work needed, stop
    if end_index is not None:
        if end_index > len(result.posterior):
            end_index = len(result.posterior)
    result.posterior = result.posterior.iloc[start_index:end_index].reset_index(drop=True)
    result.meta_data = {}

    if args.use_rift_samples:
        rift_time_samples = np.array(result.posterior['time']) # save copy of original samples
        result.posterior  = result.posterior.drop(columns=['lnL','ps'])
        # The key_sap_dict does not have an 'eccentricity' key since both RIFT and Bilby use "eccentricity" as the key.
        # DO NOT ADD THIS TO THE key_swap_dict; THIS WILL CAUSE AN ERROR USING ECCENTRIC WAVEFORMS
        if args.use_eccentricity:
            key_swap_dict = {'m1':'mass_1', 'm2':'mass_2', 'a1x':'spin_1x', 'a1y':'spin_1y', 'a1z':'spin_1z',
                             'a2x':'spin_2x', 'a2y':'spin_2y', 'a2z':'spin_2z', 'incl':'iota', 'time':'geocent_time',
                             'phiorb':'phase', 'p':'log_prior', 'distance':'luminosity_distance', 'lambda1':'lambda_1', 'lambda2':'lambda_2',
                             'meanPerAno':'mean_per_ano'}
            key_swap_dict_backwards = dict(zip(key_swap_dict.values(), key_swap_dict.keys()))

        else:
            key_swap_dict = {'m1':'mass_1', 'm2':'mass_2', 'a1x':'spin_1x', 'a1y':'spin_1y', 'a1z':'spin_1z',
                             'a2x':'spin_2x', 'a2y':'spin_2y', 'a2z':'spin_2z', 'incl':'iota', 'time':'geocent_time',
                             'phiorb':'phase', 'p':'log_prior', 'distance':'luminosity_distance', 'lambda1':'lambda_1', 'lambda2':'lambda_2'
                             }
            key_swap_dict_backwards = dict(zip(key_swap_dict.values(), key_swap_dict.keys()))
            

        names = list(result.posterior.keys())  # dangerous to have iterator tied to changing structure
        for old_key in names:
            if old_key in key_swap_dict:
                result.posterior[key_swap_dict[old_key]] = result.posterior[old_key]
                del result.posterior[old_key]
else:
  raise Exception(" Unknown posterior_sample_file format ")          

rift_has_tides = False
if args.use_rift_samples:
    tidal_columns = {'lambda_1', 'lambda_2'}
    present_tides = tidal_columns.intersection(result.posterior.columns)
    if present_tides and present_tides != tidal_columns:
        raise ValueError("RIFT reweighting requires both component tidal columns or neither")
    rift_has_tides = bool(present_tides)
    if not rift_has_tides and key_swap_dict is not None:
        # Preserve the existing output columns for non-tidal RIFT text samples.
        result.posterior['lambda_1'] = 0.
        result.posterior['lambda_2'] = 0.

ifos = data.interferometers
time_marginalization_interval = args.data_integration_window_half #args.time_marginalization_interval

spline_calibration_envelope_dict = data.meta_data['command_line_args'].get('spline_calibration_envelope_dict')
if isinstance(spline_calibration_envelope_dict, str):
    spline_calibration_envelope_dict = bilby_pipe.utils.convert_string_to_dict(spline_calibration_envelope_dict)
calibration_correction_type = data.meta_data['command_line_args'].get(
    'calibration_correction_type')
ifos_for_reweighting = deepcopy(ifos)
for ifo in ifos: # removes any model for the calibration that was set up in the file
    ifo.calibration_model = bilby.gw.calibration.Recalibrate()

if args.data_integration_window_half: #args.time_marginalization:
    result.posterior['geocent_time'] = ifos.start_time * np.ones(len(result.posterior))
    if 'time_jitter' not in result.posterior.keys():
        result.posterior['time_jitter'] = np.zeros(len(result.posterior))

if args.phase_marginalization:
    if not args.use_rift_samples:
        result.posterior['phase'] = np.zeros(len(result.posterior))
if args.use_gwsignal_lmax_nyquist is not None:
    args.use_gwsignal = True  # force setting, in case of fallthrough
if args.use_gwsignal:
    args.h_method = 'gws_hlmoft' 

# Setting up the waveform generator using the data dump features
fref = data.meta_data['command_line_args']['reference_frequency']
if args.fref:
    fref = args.fref
waveform_arguments = dict(
    reference_frequency=fref,
    minimum_frequency=args.fmin,
    waveform_approximant=data.meta_data['command_line_args']['waveform_approximant'],
    sampling_frequency=ifos.sampling_frequency,
    h_method=args.h_method)

# Same waveform options as ILE (integrate_likelihood_extrinsic_batchmode, analyze_event):
# 2 s post-merger FD alignment unless the user's --extra-waveform-kwargs overrides it.
extra_waveform_kwargs={'fd_alignment_postevent_time': 2}
if args.internal_waveform_fd_L_frame:
    extra_waveform_kwargs['fd_L_frame'] = True
if args.internal_waveform_fd_no_condition:
    extra_waveform_kwargs['no_condition'] = True
if args.use_gwsignal_lmax_nyquist is not None:
    extra_waveform_kwargs['lmax_nyquist'] = int(args.use_gwsignal_lmax_nyquist)
def _legacy_unquoted_dict(text):
    """Parse '{key: value, ...}' with unquoted keys.

    Submit hosts running RIFT <= 0.0.17.9 strip the key quotes on the way through
    Condor, so existing DAGs still deliver this form.  Values are parsed as literals
    where possible ('True' -> True), else kept as stripped strings.
    """
    result = {}
    for item in text.strip()[1:-1].split(','):
        if item.strip():
            key, value = item.split(':', 1)
            try:
                result[key.strip()] = ast.literal_eval(value.strip())
            except (ValueError, SyntaxError):
                result[key.strip()] = value.strip()
    return result

if args.extra_waveform_kwargs:
    try:
        my_arg_dict = eval(args.extra_waveform_kwargs)
    except (NameError, SyntaxError):
        my_arg_dict = args.extra_waveform_kwargs
    if isinstance(my_arg_dict, str):
        try:
            my_arg_dict = eval(my_arg_dict)
        except (NameError, SyntaxError):
            my_arg_dict = _legacy_unquoted_dict(my_arg_dict)
    if not isinstance(my_arg_dict, dict):
        raise TypeError("--extra-waveform-kwargs must be a dictionary")
    extra_waveform_kwargs.update(my_arg_dict)
waveform_arguments['extra_waveform_kwargs'] = extra_waveform_kwargs
if args.waveform_approximant:
    waveform_arguments['waveform_approximant'] = args.waveform_approximant

if args.use_rift_samples:
    waveform_arguments['Lmax'] = args.l_max
#    waveform_arguments['waveform_approximant'] = 'SEOBNRv4PHM'
    if rift_has_tides:
        wf_func = (rift_source.RIFT_lal_eccentric_tidal_binary if args.use_eccentricity
                   else rift_source.RIFT_lal_tidal_binary)
    elif args.use_eccentricity:
        wf_func = rift_source.RIFT_lal_eccentric_binary_black_hole
    else:
        wf_func = rift_source.RIFT_lal_binary_black_hole
else:
    wf_func = eval('bilby.gw.source.'+data.meta_data['command_line_args']['frequency_domain_source_model'])

waveform_generator = bilby.gw.waveform_generator.WaveformGenerator(
            frequency_domain_source_model=wf_func,
            sampling_frequency=ifos.sampling_frequency,
            duration=ifos.duration,
            start_time=ifos.start_time,
            waveform_arguments=waveform_arguments)

# Setting up the calibration priors given the spline files for each interferometer
# This is used to generate draws of the calibration uncertainty from their prior
priors = bilby.core.prior.PriorDict()
envelopes = {}
for ifo in ifos_for_reweighting:
    if ifo.name not in (spline_calibration_envelope_dict or {}):
        # Bilby Pipe already constructed the constant-uncertainty spline.
        priors.update(dump_spline_priors(data, ifo))
        continue
    calibration_file_path = f'{spline_calibration_envelope_dict[ifo.name]}'
    if args.use_local_cal_files:
        calibration_file_path = './cal_envelopes/' + os.path.basename(calibration_file_path) # force local, specific name. Copied in place earlier
    if args.adaptive_calibration and args.use_local_cal_files:
        # The DAG stages Bilby ini envelopes using detector names.
        staged = os.path.join("cal_envelopes", f"{ifo.name}.txt")
        if os.path.isfile(staged):
            calibration_file_path = staged
    ifo_calibration_priors = bilby.gw.prior.CalibrationPriorDict.from_envelope_file(
        calibration_file_path, ifo.minimum_frequency, ifo.maximum_frequency,
        getattr(ifo.calibration_model, "n_points", 10), ifo.name, correction_type=correction_type_for_ifo(
            calibration_correction_type, ifo.name,
            parse_dict=bilby_pipe.utils.convert_string_to_dict))

    # TODO FOR DEBUGGING PURPOSES
    # for key in ifo_calibration_priors.keys():
    #     if 'amp' in key:
    #         ifo_calibration_priors[key] = bilby.core.prior.DeltaFunction(peak=0)
    #     elif 'phase' in key:
    #         ifo_calibration_priors[key] = bilby.core.prior.DeltaFunction(peak=0)

    priors.update(ifo_calibration_priors)
    if args.adaptive_calibration:
        envelopes[ifo.name] = dict(file=os.path.basename(calibration_file_path),
                                   sha256=postprocess.sha256_file(calibration_file_path),
                                   correction_type=correction_type_for_ifo(
                                       calibration_correction_type, ifo.name,
                                       parse_dict=bilby_pipe.utils.convert_string_to_dict))

# Documentation: priors used for cal marg!  
#   Important sanity check
print(" CALMARG PRIORS")
for name in priors:
    print(name, priors[name])


marg_priors = bilby.core.prior.PriorDict() # priors for the non-calibration likelihood


if args.data_integration_window_half: # args.time_marginalization:
    priors['geocent_time'] = bilby.core.prior.Uniform(
        float(data.meta_data['command_line_args']['trigger_time']) - time_marginalization_interval,
        float(data.meta_data['command_line_args']['trigger_time']) + time_marginalization_interval)

    marg_priors['geocent_time'] = bilby.core.prior.Uniform(
        float(data.meta_data['command_line_args']['trigger_time']) - time_marginalization_interval,
        float(data.meta_data['command_line_args']['trigger_time']) + time_marginalization_interval)

if args.phase_marginalization:
    priors['phase'] = bilby.core.prior.Uniform(0, 2 * np.pi)
    marg_priors['phase'] = bilby.core.prior.Uniform(0, 2 * np.pi)

# Setting up the output for the calibration draw files
calibration_lookup_table = {}
for ifo in ifos:
    extra_string='-{}-'.format(start_index)
    if args.internal_use_common_cal_draws:
        extra_string=''
    calibration_lookup_table[ifo.name] =\
                        f'{outdir}/{ifo.name}{extra_string}_calibration_file.h5'

# WARNING: time marginalization is done with *bool*, so actual value of time window  is NOT USED.
original_likelihood = bilby.gw.GravitationalWaveTransient(
    interferometers=ifos, waveform_generator=waveform_generator,
    time_marginalization=args.data_integration_window_half,
    phase_marginalization=args.phase_marginalization, priors=marg_priors)

if args.adaptive_calibration:
    if result.posterior.empty:
        raise ValueError("No source rows to reweight")
    if ("geocent_time" not in result.posterior
            or not np.all(np.isfinite(result.posterior["geocent_time"]))):
        raise ValueError("Adaptive calibration requires a finite geocentric time for each source row")
    first = start_index or 0
    options = vars(args).copy()
    for key in ("start_index", "end_index", "data_dump_file", "posterior_sample_file"):
        del options[key]
    identity = dict(schema=postprocess.SCHEMA_VERSION,
                    posterior_sha256=postprocess.sha256_file(args.posterior_sample_file),
                    dump_sha256=postprocess.sha256_file(args.data_dump_file),
                    versions={module.__name__: getattr(module, "__version__", None)
                              for module in (bilby, bilby_pipe, np, scipy, lal, lalsimulation)},
                    source_sha256=postprocess.sha256_file(rift_source.__file__),
                    worker_sha256=postprocess.sha256_file(__file__),
                    estimator_sha256=postprocess.sha256_file(postprocess.__file__),
                    fitter_sha256=postprocess.sha256_file(postprocess.adaptive.__file__),
                    envelopes=envelopes, options=options)
    if "recalib_index" in result.posterior:
        raise ValueError("Adaptive calibration expects source samples without a fixed recalib_index")
    prior = postprocess.bilby_prior_parameters(priors)
    make_bank = postprocess.bilby_likelihood_factory(
        original_likelihood, ifos_for_reweighting, waveform_generator, priors)
    batch = postprocess.evaluate_batch(
        result.posterior.to_dict("records"), original_likelihood, make_bank, prior,
        seed=args.adaptive_calibration_seed, first=first,
        pilot_points=args.adaptive_calibration_pilot_points,
        pilot_curves=args.adaptive_calibration_pilot_curves,
        evaluation_curves=args.number_of_calibration_curves,
        draw_calibration=args.dump_cal_realization)
    print(f"Inner calibration ESS median: {np.median(batch['inner_ess']):.6g}; "
          f"largest curve share: {np.max(batch['largest_curve_share']):.6g}")
    relative, _ = postprocess.normalized_source_weights(batch["log_weights"])
    if start_index is not None or end_index is not None:
        postprocess.write_batch(f"{outdir}/weight_files/adaptive_s{first}.npz", identity, first, batch)
    else:
        postprocess.write_batch(f"{outdir}/adaptive_calibration.npz", identity, first, batch)
        postprocess.write_weights(f"{outdir}/weights.dat", batch["log_weights"])
        # Resample the input source rows, including their original time column.
        extension = os.path.splitext(args.posterior_sample_file)[1]
        if extension == ".json":
            source = bilby.core.result.read_in_result(args.posterior_sample_file)
        else:
            source = bilby.core.result.Result()
            source.posterior = pd.DataFrame(np.genfromtxt(
                args.posterior_sample_file, names=True, ndmin=1))
        if args.dump_cal_realization:
            cols = postprocess.calibration_columns(batch, len(source.posterior))
            source.posterior = source.posterior.assign(**cols)
        rng = np.random.default_rng(np.random.SeedSequence([args.adaptive_calibration_seed, 1]))
        source.posterior = source.posterior.iloc[rng.random(len(relative)) < relative]
        postprocess.write_posterior(f"{outdir}/reweighted_posterior_samples.dat",
                                    source.posterior)
    sys.exit(0)

calibration_likelihood = bilby.gw.GravitationalWaveTransient(
    interferometers=ifos_for_reweighting, waveform_generator=copy(waveform_generator),
    number_of_response_curves=args.number_of_calibration_curves, calibration_marginalization=True,
    priors=priors, time_marginalization=args.data_integration_window_half, phase_marginalization=args.phase_marginalization,
    calibration_lookup_table=calibration_lookup_table)

print(f'Log noise evidence: {original_likelihood.noise_log_likelihood()}')

# TODO have not yet implemented the parameter reconstruction in the case where
# time and calibration marginalization are used
if args.data_integration_window_half: # time_marginalization:
    conversion_function = None
else:
    conversion_function = bilby.gw.conversion.generate_all_bbh_parameters

# Setting up the resume and weight file names
resume_file = None
if rift_has_tides and (start_index is not None or end_index is not None):
    first = 0 if start_index is None else start_index
    last = first + len(result.posterior)
    weights_file = f'{outdir}/weight_files/tidal_weights_s{first}e{last}.dat'
elif (start_index != None) and (end_index != None):
    weights_file = f'{outdir}/weight_files/weights_s{start_index}e{end_index}.dat'
elif start_index != None:
    weights_file = f'{outdir}/weight_files/weights_s{start_index}eNone.dat'
elif end_index != None:
    weights_file = f'{outdir}/weight_files/weights_s0e{end_index}.dat'
else:
    # Existing checkpoints for tidal inputs were evaluated with zero tides.
    resume_name = 'reweighting_tidal_resume.dat' if rift_has_tides else 'reweighting_resume.dat'
    resume_file = os.path.join(outdir, resume_name)
    weights_file = f'{outdir}/weights.dat'

reweight_func = alt_reweight
if args.internal_use_normal_reweight:
    reweight_func = bilby.core.result.reweight

if args.reevaluate_likelihood:
    result_reweighted, weights, _, _, _, _ = reweight_func(
        result, new_likelihood=calibration_likelihood, old_likelihood=original_likelihood,
        conversion_function=conversion_function, verbose_output=True,
        resume_file=resume_file, n_checkpoint=5000,
        use_nested_samples=args.use_nested_samples)
else:
    result_reweighted, weights, _, _, _, _ = reweight_func(
        result, new_likelihood=conversion_function,
        conversion_function=bilby.gw.conversion.generate_all_bbh_parameters, verbose_output=True,
        resume_file=resume_file, n_checkpoint=5000,
        use_nested_samples=args.use_nested_samples)



    
# Save the weights to a file, with the sample index in the name
np.savetxt(weights_file, weights)

if args.dump_cal_realization:
    # Save callibration realization
    extended_posterior_file = weights_file[:-4]+'.extended_posterior'
    recal_indx_array = np.zeros(len(result.posterior),dtype=int)
    new_posterior = copy(result.posterior)  # includes existing fields
    recal_file_dict={}; cal_names_for = {}
    # DRAW CAL REALIZATIONS FOR EACH SAMPLE
    for indx in range(len(result.posterior)):
        dict_samples = {key: result.posterior[key][indx] for key in result.posterior}
        calibration_likelihood.parameters = dict_samples
        try:
            recal_indx_array[indx] = int(calibration_likelihood.generate_calibration_sample_from_marginalized_likelihood())
        except:
            # sometimes probabilities are 'nan'
            recal_indx_array[indx] = -1
    bad_indexes = recal_indx_array == -1   # boolean
    bad_indexes_array=None
    has_bad=False
    print(bad_indexes, np.sum(bad_indexes))
    if np.sum(bad_indexes) > 0.5:
      print("has bad items")
      bad_indexes_array = np.arange(len(bad_indexes))[bad_indexes]
      has_bad=True
    #  ADD THEM TO THE RESULT OBJECT
    for ifo in ifos:
        ifo_name = ifo.name
        # add cal parameters to result file
        recal_file_dict[ifo.name] = h5py.File(calibration_lookup_table[ifo.name], 'r')
        cal_param_names = recal_file_dict[ifo.name]["CalParams"]["table"].dtype.names
        cal_param_names = [x for x in cal_param_names if 'recalib' in x]
        cal_param_names_freq = [x for x in cal_param_names if 'frequency' in x]
        cal_param_names_rest = list( set(cal_param_names) - set(cal_param_names_freq) )
        cal_names_for[ifo_name] =  cal_param_names_rest
        # assign blank entries for remaining parameters
        cal_args = dict(zip( cal_param_names_rest, [ np.zeros(len(new_posterior))  for x in cal_param_names_rest] ) )
        new_posterior = new_posterior.assign(**cal_args) # empty arrays
        freq_values = [ recal_file_dict[ifo.name]["CalParams"]["table"][name][0]  for name in cal_param_names_freq]
        cal_args = dict(zip( cal_param_names_freq, [ freq_values[indx]*np.ones(len(new_posterior))  for indx in range(len(freq_values))] )) # frequency values
        new_posterior = new_posterior.assign(**cal_args)

        # now add cal results, based on cal index.
        for name in cal_names_for[ifo_name]:
            values = recal_file_dict[ifo.name]["CalParams"]["table"][name][    recal_indx_array]
            bad_indexes = (recal_indx_array == -1)
            values[bad_indexes] = float('nan')  # these will not be selected anyways
            new_posterior[name] = values
            #for indx_event in range(len(result.posterior)):
            #    new_posterior.loc[indx_event,name] = recal_file_dict[ifo.name]["CalParams"]["table"][name][    recal_indx_array[indx_event]]

    # remove events with no cal sample generated 
    if has_bad:
       print(" WARNING: Some samples have no cal realization generated ", len(bad_indexes_array))
       print(" WARNING: These will be retained nominally to preserve shape for later recombination ")
       
    # Re-insert RIFT key names if needed
    if args.use_rift_samples and key_swap_dict_backwards is not None:
        new_posterior.rename(columns=key_swap_dict_backwards,inplace=True)
        #names = list(new_posterior.keys())  # dangerous to have iterator tied to changing structure
        # for old_key in names:
        #     if old_key in key_swap_dict:
        #         new_posterior[key_swap_dict_backwards[old_key]] = new_posterior[old_key]
        #         del new_posterior[old_key]
        # delete some undesired fields
        undesired_fields = ['neff','time_jitter', 'p']
        overlap = set(undesired_fields).intersection(set(new_posterior.columns))
        for name in undesired_fields:          
            if name in new_posterior.columns:
                new_posterior.drop(columns=name,inplace=True)

        # rewrite time field: bilby internally distorts it somehow, restore actual values from input
        new_posterior['time'] = rift_time_samples
    elif args.use_rift_samples and rift_time_samples is not None:
        # JSON already uses Bilby column names.
        new_posterior['geocent_time'] = rift_time_samples

            
    # WRITE TO FILE
    #   - problem with corrupted output if job fails on write (happens too often)
#    new_posterior.to_csv(extended_posterior_file,sep=' ',index=False)
    with open(extended_posterior_file, 'w+') as f:
        new_posterior.to_csv(f,sep=' ',index=False)
        f.flush()

    # DELETE CAL FILES
    for name in calibration_lookup_table:
        try:
          os.remove(calibration_lookup_table[name])
        except:
          print(" Can't remove  file")        
        
    # with tempfile.NamedTemporaryFile(mode='w+',delete=False) as temp:
    #     print(" Writing to temporary file: ".temp.name)
    #     new_posterior.to_csv(temp.name,sep=' ',index=False)
    #     shutil.copy(temp.name, extended_posterior_file)
        #os.rename(temp.name, extended_posterior_file)
        


if (start_index == None) and (end_index == None):
    if placeholder_prior:
        result_reweighted.posterior.drop(columns=["log_prior"], errors="ignore", inplace=True)
    result_reweighted.save_posterior_samples(filename=outdir+'/reweighted_posterior_samples.dat', outdir=outdir)
