# Sampling polarization relative to projected J

Pass `--ile-sample-psi-j` to `util_RIFT_pseudo_pipe.py` or put the following
in the run ini. Both the iterative ILE workers and ILE_extr inherit the option.

```ini
[rift-pseudo-pipe]
ile-sample-psi-j = True
ile-sampler-method = "AV"
```

The option selects AV when the sampler is unspecified. An explicit conflicting
sampler is an error. Use a batchmode executable and package containing
this change, including inside worker containers. Leave adaptation enabled.

For a direct batchmode invocation add these flags to the event arguments.

```text
--sample-psi-j --sampler-method AV --internal-waveform-fd-L-frame
--time-marginalization --vectorized --gpu --force-xpy
```

The option enables AV adaptation in polarization and orbital phase. To isolate
the coordinate change in a comparison, use `--force-adapt-all` in both arms.
Leave inclination free. The driver and pipeline reject an inclination pin
combined with cosine sampling because the two options can give the same
number different meanings. Compare the physical conditional polarization
distributions at the same intrinsic points. A narrow ridge can broaden
while the marginal likelihood stays unchanged.

The pipeline rejects manual `--no-adapt` and conflicting sampler requests.
For a fixed sky, give right ascension and declination in equatorial radians.
Either pin disables network rotation. A declination pin also disables
sampling in sine of declination. These rules apply with either polarization
coordinate, including direct batchmode calls.

## Convention

Let L be the orbital axis and N the sightline with polar angle iota and
azimuth pi/2 minus orbital phase. Use the PN reference angular momentum from
`TotalAngularMomentumAtReferenceOverM2` for each intrinsic row. The signed
angle from the projection of L to that of J is

```text
alpha = atan2(N . (L x J), L . J - (N . L)(N . J))
psi_J = psi_L + alpha  (mod 2 pi)
```

The offset depends on the binary, inclination and orbital phase. The
triangular transformation has unit Jacobian. Translation preserves the full
uniform prior and the detector response repeats after pi. The implementation
cancels sin(iota) before taking the limit at either L pole. Where the
projection of J vanishes the origin is arbitrary and the code uses zero shift.

AV bins the translated angle. NoLoop, time resampling and the XML output use
physical psi_L. The driver supports L-frame LAL modes and SEOBNRv5PHM through
GWSignal. It requires sampled polarization, explicit orbital phase and a
positive reference frequency. Distance marginalization can keep phase explicit.
A pinned or truncated polarization prior would have moving boundaries.
Analytic phase marginalization, rotated phase coordinates and external
proposal files also require different handling.

A joint fit retaining the angles can use `psiJ_projected`, or
`cos_2psiJ_projected` and `sin_2psiJ_projected` for continuity across the cut.
Provide both masses, Cartesian spins, incl, phiref, psi and the reference
frequency. Include the fmin column when it exceeds fref so the fit and
sampler use the same frequency. If a table contains fref, any explicit
frequency argument must agree with it. This prevents geometric4 and
polarization from using inconsistent reference spins. The EOS converters
also require the orientation columns. List each physical input once. If the
table includes derived quantities like chirp mass, the component masses
and Cartesian spins determine the projection. This keeps each spin with its
body even when the lighter body comes first.

Legacy `psiJ` denotes a source-frame azimuth. Ordinary
intrinsic CIP receives an angular integral and cannot recover a conditional angular
distribution. The geometric4 transverse-spin fit is an independent choice.
