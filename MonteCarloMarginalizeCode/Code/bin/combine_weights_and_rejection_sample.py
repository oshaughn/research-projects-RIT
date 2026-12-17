#! /usr/bin/env python
"""
Combine calibration weights and rejection-sample the posterior.

When the worker uses --use_rift_samples True on a JSON posterior, pass
--use-rift-samples here too. RIFT and native Bilby JSON can use identical
column names. Old RIFT tidal batches must be recomputed in the corrected
tidal_weights namespace before they can be combined.
"""

import argparse
import os

import numpy as np
import pandas as pd
from glob import glob

import bilby

def sortKeyFunc(s):
    file = s.split('/')[-1]
    file_num = file.lstrip('weights_s')
    number = file_num.split('e')[0]
    return int(number)
def name_to_key(s):
    file= os.path.basename(s)
    #print(s, file)
    return file.split('.', 1)[0].rsplit('_', 1)[-1]
def key_to_bounds(key):
    start_str,end_str = key.replace('s','').split('e')
    return [int(start_str),int(end_str)]
def index_of(sub_str, my_list):
    # find instance in list where sub_str present. There is only one
    # Horrible for loop implementation
    for indx in np.arange(len(my_list)):
        if sub_str in my_list[indx]:
            return int(indx)
saved_dtype=None
def check_valid_import(fname,size=None):
    try:
        #dat = np.genfromtxt(fname,names=True)
        my_in = pd.read_csv(fname, sep=' ')
        # size check
        if not(size is None):
            if len(my_in) == size:
                return True
            else:
                return False
    except:
        return False
    return True

def is_rift_tidal_text(filename):
    if os.path.splitext(filename)[1] not in (".dat", ".txt"):
        return False
    names = set(np.genfromtxt(filename, names=True, max_rows=1).dtype.names or ())
    return {"m1", "m2", "lnL", "ps"}.issubset(names) and bool(
        names.intersection({"lambda1", "lambda2", "lambda_1", "lambda_2"}))


def load_input_posterior(filename):
    extension = os.path.splitext(filename)[1]
    if extension == ".json":
        return bilby.core.result.read_in_result(filename)
    if extension not in (".txt", ".dat"):
        raise ValueError(f"Unknown posterior format: {extension}")
    result = bilby.core.result.Result()
    result.posterior = pd.DataFrame(np.genfromtxt(filename, names=True, ndmin=1))
    result.meta_data = {}
    return result


def tidal_batch_ranges(paths, legacy_paths):
    ranges = [key_to_bounds(name_to_key(path)) for path in paths]
    prefix_end = 0
    for start, end in ranges:
        if start != prefix_end or end <= start:
            raise ValueError("Tidal batch ranges must form a contiguous prefix of the posterior")
        prefix_end = end
    for path in legacy_paths:
        _, end = key_to_bounds(name_to_key(path))
        if end > prefix_end:
            raise ValueError("Legacy calibration ranges remain without corrected tidal weights. "
                             "Regenerate the remaining tidal calibration batches.")
    return ranges


parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
parser.add_argument("sample_file")
parser.add_argument("weights_file_directory")
parser.add_argument("--use-rift-samples", action="store_true",
                    help="Require corrected tidal weights when reweighting JSON with the RIFT source model.")
parser.add_argument("--adaptive-calibration", action="store_true",
                    help="Combine verified adaptive calibration batches.")
parser.add_argument("--adaptive-expected-count", type=int,
                    help="Requested source count for adaptive batches. Defaults to all rows.")
parser.add_argument("resampling_args", nargs="*",
                    help="One positional token targets ESS; two allow sampling with replacement.")
args = parser.parse_intermixed_args()
sample_file = args.sample_file
weights_file_directory = args.weights_file_directory
allow_alternate = bool(args.resampling_args)
allow_duplicates = len(args.resampling_args) > 1

outdir = os.path.dirname(os.path.abspath(sample_file))

if args.adaptive_calibration:
    from RIFT.calmarg import postprocess

    result = load_input_posterior(sample_file)
    log_weights, calibrations, seed = postprocess.load_batches(
        weights_file_directory, sample_file, len(result.posterior), args.adaptive_expected_count)
    result.posterior = result.posterior.iloc[:len(log_weights)].reset_index(drop=True)
    if calibrations:
        result.posterior = result.posterior.assign(**pd.concat(calibrations, ignore_index=True))
    relative, probabilities = postprocess.normalized_source_weights(log_weights)
    postprocess.write_weights(f"{outdir}/weights.dat", log_weights)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    if allow_alternate:
        available = len(log_weights) if allow_duplicates else np.count_nonzero(probabilities)
        count = min(available, int(1 / np.sum(probabilities**2)) + 1)
        result.posterior = result.posterior.sample(
            n=count, weights=probabilities, replace=allow_duplicates, random_state=rng)
    else:
        result.posterior = result.posterior.iloc[rng.random(len(relative)) < relative]
    postprocess.write_posterior(f"{outdir}/reweighted_posterior_samples.dat", result.posterior)
    raise SystemExit(0)

legacy_weights = glob(os.path.join(weights_file_directory, "weights*dat"))
tidal_weights = glob(os.path.join(weights_file_directory, "tidal_weights_s*e*.dat"))
input_result = None
if os.path.splitext(sample_file)[1] == ".json":
    if args.use_rift_samples:
        input_result = load_input_posterior(sample_file)
        tidal_columns = {"lambda_1", "lambda_2"}
        present_tides = tidal_columns.intersection(input_result.posterior.columns)
        if present_tides and present_tides != tidal_columns:
            parser.error("RIFT JSON requires both component tidal columns or neither.")
        use_tidal_batches = bool(present_tides)
    else:
        if tidal_weights and not legacy_weights:
            parser.error("Corrected RIFT JSON weights require --use-rift-samples.")
        use_tidal_batches = False
else:
    use_tidal_batches = bool(tidal_weights) or is_rift_tidal_text(sample_file)
if use_tidal_batches:
    if not tidal_weights:
        raise ValueError("No corrected tidal weights found. Regenerate the tidal calibration batches.")
    fnames_weights = sorted(tidal_weights, key=lambda path: key_to_bounds(name_to_key(path)))
    ranges = tidal_batch_ranges(fnames_weights, legacy_weights)
    if input_result is None:
        input_result = load_input_posterior(sample_file)
    if ranges[-1][1] > len(input_result.posterior):
        raise ValueError("Tidal batch range exceeds the input posterior")
    expected_extended = [os.path.splitext(path)[0] + ".extended_posterior" for path in fnames_weights]
    fnames_extended_post = [path for path in expected_extended if os.path.isfile(path)]
else:
    fnames_weights = legacy_weights
    fnames_extended_post = glob(os.path.join(weights_file_directory, "weights*extended_posterior"))

have_extended = bool(fnames_extended_post)
indx_result_to_downselect = None
if have_extended and use_tidal_batches:
    for path, (start, end) in zip(expected_extended, ranges):
        if not check_valid_import(path, size=end - start):
            raise ValueError(f"Missing or incomplete extended tidal posterior for rows {start}:{end}")
elif have_extended:
    k_low, k_high = key_to_bounds(name_to_key(fnames_weights[0]))
    n_stride = k_high - k_low  # Legacy batches assume a common size.
    # perform safety check, downselect
    keys_weights = [name_to_key(s) for s in fnames_weights] # key list
    keys_post = [name_to_key(s) for s in fnames_extended_post if check_valid_import(s,size=n_stride)] # key list
    v = set(keys_weights).intersection(set(keys_post)); print(v)
    keys_common = list(v) # remove duplicates
    print(keys_weights, keys_common, keys_post)
    print(len(keys_common), len(keys_weights), len(keys_post))
    indx_post    = [index_of(s, fnames_extended_post) for s in keys_common]
    indx_weights = [index_of(s, fnames_weights) for s in keys_common]
    #print(indx_post, indx_weights)
    # downselect the two lists
    fnames_weights       = np.array(fnames_weights)[indx_weights]
    fnames_extended_post = np.array(fnames_extended_post)[indx_post]
else:
    # Now, find integer ranges we need to preserve from the files, so it maps to our order
    # in case we have job failures or other corrpution 
    indx_net = []
    for fname in fnames_weights:
        start,end = key_to_bounds(name_to_key(fname))
        indx_net += range(start,end)
    indx_result_to_downselect = np.array(indx_net)


if have_extended and len(fnames_extended_post) ==len(fnames_weights):
    # important to import them IN ORDER -- see above
    #fnames_extended_post.sort(key=sortKeyFunc)
    # import all the data, then concatenate
    # BEWARE NUMPY MERGES OF RECORD ARRAYS: This requires care to do correctly!
    dat_individual =[]
    dtype_here=None
    dat_net = None
    for name in fnames_extended_post:
        dat_here = pd.read_csv(name,sep=' ').to_records() #np.genfromtxt(name, names=True)
        if dtype_here is None:
            dtype_here = dat_here.dtype
            dat_net = dat_here
        else:
            dat_here_reordered = dat_here[[  *dtype_here.names ]]
            dat_net = np.concatenate((dat_net, dat_here_reordered))
#        dat_individual.append(dat_here) #np.genfromtxt(name, names=True))

    result = bilby.core.result.Result()
    result.posterior = pd.DataFrame(dat_net) #   np.concatenate(dat_individual))
    if indx_result_to_downselect:
        result.posterior= result.posterior[indx_result_to_downselect] # force order change/downselect to match the files we really have
    result.meta_data = {}
else:
    result = input_result if input_result is not None else load_input_posterior(sample_file)
    if use_tidal_batches:
        result.posterior = result.posterior.iloc[:ranges[-1][1]].reset_index(drop=True)

# create the weight list
weights_individual_list = []
#weight_files = glob(f'{weights_file_directory}/*.dat')
#weight_files.sort(key=sortKeyFunc)
weight_files = fnames_weights

for index, weight_file in enumerate(weight_files):
    if use_tidal_batches:
        start, end = ranges[index]
        batch_weights = np.loadtxt(weight_file, ndmin=2)
        if batch_weights.shape != (end - start, 1):
            raise ValueError(f"Incomplete tidal weights for rows {start}:{end}")
        if not np.all(np.isfinite(batch_weights) & (batch_weights >= 0)):
            raise ValueError(f"Invalid tidal weights for rows {start}:{end}")
        weights_individual_list.append(batch_weights[:, 0])
    else:
        weights_individual_list.append(np.atleast_1d(np.genfromtxt(weight_file)))

weights = np.concatenate(weights_individual_list)
if use_tidal_batches and not np.any(weights > 0):
    raise ValueError("No positive tidal calibration weights")
np.savetxt(f'{outdir}/weights.dat', weights)

# Truncate samples to weight size, if larger
npts_wts = len(weights)
name_0 = result.posterior.keys()[0]
npts_samples = len(result.posterior[name_0])
print(" Sizes ", npts_samples, npts_wts)
weights_for_diagnostics = weights[np.isfinite(weights)]
if npts_samples > len(weights):
    print(" Truncating input samples to weight size (=requested output size) ")
    result.posterior = result.posterior.truncate(after=npts_wts-1)

print(f'Importance sampling efficiency: {np.sum(weights_for_diagnostics)**2/np.sum(weights_for_diagnostics**2)/len(weights_for_diagnostics)}')
if not(allow_alternate):
    result.posterior = bilby.core.result.rejection_sample(result.posterior, weights)
else:
    n_est = int(len(weights)*np.sum(weights_for_diagnostics)**2/np.sum(weights_for_diagnostics**2)/len(weights_for_diagnostics))+1  # effective sample size used to draw
    result.posterior = result.posterior.sample(n=n_est,weights=weights/np.sum(weights),replace=allow_duplicates)

# remove samples with nan or empty entries
result.posterior.dropna(inplace=True)
# field_names_with_cal = [x for x in list(result.posterior.columns) if 'recalib' in x and 'phase' in x]   # warning, hardcodes names
# one_field_name_with_cal = field_names_with_cal[0]
# vals = result.posterior[one_field_name_with_cal]
# bool_bad = np.logical_not(vals.notna())
# vals[bool_bad]= 0 # clean empty items so they process in 
# bool_bad = np.logical_or( bool_bad, np.isinf(vals))
# bool_bad = np.logical_or(bool_bad, np.isnan(vals))
# indx_bad = np.arange(len(bool_bad))[bool_bad]
# result.posterior.drop(indx_bad, inplace=True)

result.save_posterior_samples(filename=outdir+'/reweighted_posterior_samples.dat', outdir=outdir)
