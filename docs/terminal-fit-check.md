# Experimental terminal fit check and fair draws (O4c)

All three commands are optional. Existing pipelines, evidence, calibration
files and exports are untouched. Use a fresh output directory for each call.
Run with the RIFT environment used for this branch, including NumPy, SciPy
and pandas. Tests live in test/test_terminal_fit_check.py under Code.

## Report

For an ordinary vacuum BBH posterior with identical intrinsic measure and
likelihood settings in CIP and ILE, the log correction is the terminal ILE
**marginal** log likelihood minus the fitted marginal log likelihood. This
assumes posterior draws, no extra selection and identical priors. Check
waveform, PSD, data, marginalizations, offsets and frame before use. Do not
use with tempered samples, supplemental likelihoods, mixed settings, tides,
eccentricity or in-loop calibration. Some mismatches cannot be detected from
the tables. This version supports classic XML only. Use the O4c worker XML and its own likelihood sidecar.
No O4d grid reader or helper is required.

Example for terminal iteration 6, with RUN set to the original run directory.
Collect only 13-column marginal EXTR records, excluding converted sample
tables and retries. Use an existing verified concatenation if available.

    find "$RUN/iteration_6_ile" -maxdepth 1 -type f -name 'EXTR_out*.dat' -exec cat {} + > records.dat
    util_RIFT_fit_check.py "$RUN" check report --iteration 6 --ile-records records.dat

The reader takes the delivered prefix of each preceding CIP worker’s
_lnL.dat after verifying the annotation against XML. It joins to the
retained posterior then to ILE using masses and all six spin components at
serialization precision. Ambiguous identities fail. The parent table uses
zero-based indices into the retained posterior and sorted concatenated worker
exports. Repeated joint draws share a parent. Report and parent files must
travel together. Hashes bind the posterior and parent table. Regenerate
after changing the fit, records or settings.

Diagnostics follow Stephen Green’s rift_fitcheck. Inspect coverage, raw and
Pareto-smoothed effective sample sizes (ESS), tail shape, residual spread
versus ILE error, and marginal shifts in millibits. direct_mb uses smoothed
weights. shift_mb subtracts the median of five seeded noise-only trials.
A flat tail has no fitted shape. A good score cannot detect missed modes.
Repeat noisy high-weight evaluations and investigate poor support before
considering a correction.

## Optional convergence veto

    convergence_test_fit.py --samples "$RUN/posterior_samples-6.dat" \
      --samples "$RUN/posterior_samples-5.dat" --iteration 6 \
      --fit-report check/report.json --min-raw-fraction 0.30 --max-shift-mb 2 \
      --method KS_1d --parameter m1 --write-file-on-success NEW_MARKER

The first file must be the current posterior. The wrapper runs this branch’s
convergence_test_samples.py with a private marker. Native O4c methods are forwarded. Use KS_1d for the smoke test.
The wrapper requires a marker even when an older child exits 1 on error. Exit 1 plus the requested fresh marker means both
checks passed. Exit 0 means continue. Exit 2 indicates an error. The example
thresholds are exploratory. The fraction uses raw ESS, a different statistic
from Green’s smoothed fraction. Partial coverage always vetoes. This is a
terminal or replay check. To use it earlier, first obtain matched independent
evaluations for the iteration. No new DAG edges or ILE jobs are generated.

## Opt-in post-calibration export

After reviewing the diagnostics, use the original pre-rejection input and
complete classic calibration batches from the same run. Set COUNT to the
declared calibration prefix size. The example ESS floor and output count
are illustrative. The caller must assess tails and scientific adequacy.

    util_RIFT_fit_check.py "$RUN" draws draw --report check/report.json \
      --count "$COUNT" --draws 10000 --seed 42 --min-parent-ess 500 \
      --confirm-matched-vacuum-equal-allocation
    (cd draws && convert_output_format_ascii2h5.py \
      --posterior-samples reweighted_posterior_samples.dat --output-file posterior_samples.h5)

This is an alternative terminal merge. Never feed it an already calibrated
posterior. It requires absolute weights_sSTARTeEND.dat shards, their paired
.extended_posterior rows (including zero lambda1 and lambda2), merged
weights.dat for a multiset check, and extrinsic_posterior_samples.dat. It
checks ranges and joint coordinates before drawing. It assumes the same
number of conditional draws per parent before uniform global thinning.
Observed counts after thinning must not be used as allocation. Single-job,
adaptive and unequal-allocation exports are outside the CLI prototype.

Conditional selection already consumed the classic lnL, p, ps and Npts
factor. Add the raw parent log correction to the log calibration ratio
once, normalize globally and sample complete rows with replacement. No
Pareto smoothing enters the export. The output has equal mass per row,
including repeated draws. It cannot create additional information. The
summary reports ESS for rows and summed parent probabilities separately.
The audit table stores ordered calibration weights, probabilities and
indices into parents.npz. indices.npy maps each final draw to the original
joint prefix. Keep these files private alongside the report. A failed
ESS floor leaves diagnostics without a posterior. Do not use partial output
from any failed invocation.
