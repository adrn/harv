# Running harv at scale

This document contains some guidance for population-scale rejection sampling with
`harv`.
The standard setup is: one shared prior samples library / cache file, one
`run_with_samples` call per source, thousands to millions of sources.

The first section below is about hardware and settings. The second is about the
failure modes that only show up once you are running many sources at once, most of
which produce wrong answers that look plausible.


## Making it fast

Per-source wall time is, to a good approximation,

$$
t \approx M \times N_\text{obs} \times \tau_{mn}
$$

where $M$ is the prior library size (number of prior samples), $N_\text{obs}$ is the
(padded) number of epochs, and $\tau_{mn}$ is the time to evaluate the model at one
prior draw.
$\tau_{mn}$ depends on the model, the data type, and the parameterization.
Astrometric models carry more linear columns than radial velocity models and are
correspondingly slower, and `ThieleInnesAstrometry` integrates its exact
orientation prior numerically (about 4·10³ quadrature nodes) on top of that. The
rejection sampler skips this integral for prior samples whose likelihood is negligible
(see `skip_negligible_samples` below), so $\tau_{mn}$ also depends on the data.
We recommend benchmarking your own hardware and model on sources in your dataset that
span the range of epoch counts.

### Choosing an astrometric parameterization

The three *Gaia* parameterizations, `StandardAstrometry`,
`ThieleInnesAstrometry`, and `AugmentedThieleInnesAstrometry`, put the same
prior on the orbit and give the same evidence. They differ in what is sampled, so the
choice between them is about speed, and what matters is the time it takes to reach the
effective sample size (ESS) you need, not the cost of one likelihood call. Which one is
fastest depends mostly on the sampler, and which sampler to use depends on the data.
The numbers below are times to an ESS of 256, measured on simulated DR4-like data (66
epochs over 5.5 years), on the Gaia-4 astrometry from the DR4 pre-release, and on the
joint Hipparcos and *Gaia* fit of HD 4747 (see the
{doc}`HD 4747 tutorial <tutorials/astrometry/2-hipparcos-gaia-hd4747>`).

The rejection sampler suits non-detections, weak signals, and orbits longer than the
baseline. `ThieleInnesAstrometry` integrates over two variables that
`AugmentedThieleInnesAstrometry` samples, so it needs fewer prior samples: about 2 times
fewer for non-detections and for orbits with a total signal-to-noise ratio (S/N) of 3,
and 5 to 14 times fewer at S/N = 10 and for partial orbits (medians over five simulated
data sets per case). Each sample costs more, and how much more depends on how many
integrals the sampler can skip. With the default priors, which sample the parallax,
most samples have a parallax that the data rule out, and `ThieleInnesAstrometry` cost
1.5 to 3.5 times as much per sample. It was then 2.5 to 5 times faster to a given ESS at
S/N = 10 and for partial orbits, and about 1.6 times slower for non-detections and
S/N = 3, where both typically took less than 2 seconds.

If you know the parallax, pass it as `scale_parallax` (see below), which was faster in
all of these tests. For a weak signal there is then little left to skip, and
`AugmentedThieleInnesAstrometry` was the faster one, by about 15 times for
non-detections and S/N = 3, 6 times at S/N = 10, and 1.3 to 2 times for partial orbits.
At S/N = 30, most samples are negligible again and `ThieleInnesAstrometry` was 2 times
faster. We measured this on the CPU of an Apple M4 Max, where the integral costs about 30
times as much as the rest of the likelihood. On an x86 workstation it was about 4 times,
so if speed matters for your data set, benchmark both on your hardware.

We do not recommend `StandardAstrometry` with the rejection sampler for detected
orbits. It samples the three orientation angles $(\omega, \Omega, \cos i)$ on top of
the period, eccentricity, and phase, and once the data pin down the angles, the
acceptance rate drops so far that it was 40 to 500 times slower.

For detected orbits (a signal-to-noise ratio of about 10 or more), we recommend NUTS,
started from a short rejection run (as in the
{doc}`Gaia-4 case study <tutorials/case-studies/Gaia-4>`). This includes very strong
signals and orbits like that of Gaia-4, for which the rejection sampler does not reach
a useful ESS if it samples the parallax. (With `scale_parallax`,
`ThieleInnesAstrometry` reached an ESS of about 30 for Gaia-4 in 9 seconds.) With
`AugmentedThieleInnesAstrometry`, NUTS reached an ESS of 256 in 7 to 10 seconds on all of
these, including the rejection run.
`ThieleInnesAstrometry` was 7 to 9 times slower, because NUTS needs the gradient of
its numerical integral, and most of that time goes into the warmup.
`StandardAstrometry` was close to the augmented parameterization on *Gaia*-only
fits, but on the joint fit of HD 4747 it needed about 20 times more steps per draw and
was about 6 times slower. Its angles have the $(\omega + \pi, \Omega + \pi)$ mirror
mode and, near face-on, a ridge along which only $\omega + \Omega$ is constrained, and
the Thiele-Innes parameterizations avoid both.

`ThieleInnesAstrometry(orientation_prior="gaussian")` skips the numerical
integration and is as fast as the plain linear marginalization, but it then uses
independent Gaussian priors on the four Thiele-Innes constants, which is a different
prior on the physical orbit. In the same tests, it lowered $\ln Z$ by 0.7 to 6.7 (2.2
for HD 4747) and shifted the posteriors, most of all for partial orbits, weak signals,
and HD 4747. The difference is largest exactly where the prior matters: weak signals,
evidence comparisons, and short periods, where it pulls the period posterior to the
shortest periods allowed (see the
{doc}`astrometry parameterizations tutorial <tutorials/astrometry/1-parameterizations>`).
It is fine for a quick look or a period search on data with a clear signal.

### Marginalizing over a possible second companion

Sometimes we only care about one orbit, but there may be a second companion in the data
that would bias it if we ignored it. In that case we want to include the second orbit
in the model and average over it, as cheaply as possible.

For radial velocities, add a `KeplerianCompanion` and fix its eccentricity and phase to
zero, so that the period is the only extra sampled parameter:

```python
import harv.models as hm
import numpyro.distributions as dist
from unxt import Q

nuisance = hm.KeplerianCompanion(hm.ThieleInnesRV(), name="b")
nonlinear_priors, linear_priors = nuisance.default_prior(
    period_min=Q(300, "day"),
    period_max=Q(3000, "day"),
    sigma_K0=Q(10, "km/s"),
    eccentricity=dist.Delta(0.0),
    phase_peri=dist.Delta(0.0),
)
```

The amplitude prior still includes $K = 0$, so this also works when there may be no
companion at all. In a small simulated test with a clearly detected second companion, a
circular second orbit gave 2 to 3 times more effective samples per second than a full
Keplerian one, and with no second companion there was no gain. In both cases, the
planet we cared about came out the same. This is an approximation: a circular orbit
leaves out a signal of about $e K$ at half the companion's period, so use the full
Keplerian companion if that is not small compared to your uncertainties.

For *Gaia* astrometry, use `AugmentedThieleInnesAstrometry` for both orbits, and
leave the second orbit's eccentricity and phase free. In the same kind of test with
`scale_parallax` (see below), this was typically 7 times faster than using
`ThieleInnesAstrometry` for both, and between 1.3 and 15 times over ten simulated data
sets. With a sampled parallax and no second companion in the data,
`ThieleInnesAstrometry` was about 4 times faster instead, but it took about 50 times
longer than `AugmentedThieleInnesAstrometry` with `scale_parallax`.

If the second companion's period is much longer than the baseline of the data, its
signal is close to a polynomial in time. A `MonomialTrend` then adds no sampled
parameters at all, and should be the fastest option.

### Choosing a hardware path

Within one process, `RejectionSampler` splits each likelihood batch over every local
JAX device.
GPUs are separate devices already.
A CPU is a single device by default, however many cores it has, so to split work
across cores, set the device count before JAX runs anything:

```python
import jax

jax.config.update("jax_num_cpu_devices", 8)  # or JAX_NUM_CPU_DEVICES=8
```

On a 16-core M4 Max, 8 devices made a 10<sup>6</sup>-sample Gaia-4 run 2.7x faster than
one device.
Pick a `batch_size` divisible by the device count; otherwise harv uses fewer devices
and warns.
See the spec's `batch_size` section for details.

Beyond one process, `harv` has no built-in distributed computing, so scaling out to
many sources means running one process per (user-defined) shard of sources.
This is embarrassingly parallel, so you can use whatever you have available.
We have tested using MPI/slurm and found that it works well.
The two combine: each process can itself use several devices.

In our own runs, we have found the following:

- If you have hundreds of thousands to millions of sources, you will want to use a multi-node CPU cluster. You can scale to many more cores than you can even with a few GPUs.
- If you have tens of thousands to hundreds of thousands of sources, you can use a single GPU or multiple GPUs. Or just let it run on a multi-core CPU workstation.
- If you want to run a few to a few thousand sources with a larger prior library, you should use a GPU or multiple GPUs. The GPU advantage grows with prior library size.


### Settings that matter

`batch_size`
: How many prior draws are evaluated in one vmapped step, which sets the working-set
size of the `(batch_size, n_obs, n_linear)` intermediate. The default of 100,000 is a
reasonable place to start. In our measurements (see {doc}`benchmarks/rejection`), batch
sizes from 10<sup>4</sup> to 10<sup>6</sup> changed the run time by less than 30% on both
CPU and GPU.

`max_samples_in_memory`
: By default `run` holds the whole prior library at once, about 100 bytes per prior
draw at peak for a radial velocity model (`benchmarks/results/memory/`), so
10<sup>9</sup> draws do not fit on a 48 GB GPU. Setting
`max_samples_in_memory` on the `RejectionSampler` makes `run` draw and evaluate the
library in chunks of that size, keeping only running sums and the rows it may return
between chunks. The evidence statistics, `top_k` rows, and accepted samples are exact
for the library drawn, but a chunked library is a different random draw from an
unchunked one with the same key. It must be a multiple of `batch_size`. An HDF5 cache
passed to `run_with_samples` is always streamed this way.

`skip_negligible_samples`
: `ThieleInnesAstrometry` and `ThieleInnesRV` integrate their exact priors numerically
for every prior sample. By default, the rejection sampler first computes a cheap upper
bound on each likelihood, and skips the integral if the bound is at least a factor of
$e^{-40}$ below the best likelihood found (with `top_k`, the sample must also be outside
the `top_k` best). Skipped samples still count as prior samples, and the posterior
samples and evidence don't change in practice. On an M4 Max CPU with one JAX device, this
lowered the cost per prior sample from 29 to 1.7 µs for the Gaia-4 astrometry, and by 8 to
17 times for simulated *Gaia* data with a sampled parallax. It doesn't help when few
samples are negligible, e.g., for a non-detection with `scale_parallax` or a source with
only a handful of epochs, and the bounds then add a few percent to the run time. The
integral in `ThieleInnesRV` is much cheaper, so there is less to gain: with 30 epochs,
clear detections ran 2.3 times faster and non-detections 1.4 times slower. If you use
`ThieleInnesRV` and most of your sources are non-detections, set
`skip_negligible_samples=False`. The option has no effect on NUTS. It works on a GPU too:
in our benchmarks, simulated astrometry with 8 observations, where almost nothing could be
skipped, took 16 times longer than with 16 observations.

`scale_parallax`
: The default priors on the orbit size and the proper motion have widths that scale with
the parallax. The parallax therefore has to be sampled, and most prior samples are spent
on values that the data rule out. If you know the parallax to about 10% or better, pass
it as `scale_parallax` to the parameterization's `default_prior`. This value only sets
the widths, and the parallax itself is marginalized under its own broad prior. The prior
is slightly different, because the widths are off by the fractional error of the value
you pass, so compare it with the posterior parallax afterwards. In the simulations above
(a 5 mas wide parallax prior, and data that measure the parallax to about 0.02 mas), the
same number of prior samples gave 60 to 90 times more effective samples. Each sample
costs more, so the ESS per second increased by 3 to 11 times with
`ThieleInnesAstrometry` and by 30 to 50 times with `AugmentedThieleInnesAstrometry`.

`n_requested_samples`
: If you know how many posterior samples you want but not how many prior draws it will
take, pass `n_requested_samples` to `run` or `run_with_samples`. The library is then
drawn in chunks that double in size, starting at `batch_size`, and the run stops as
soon as that many samples are accepted. `n_prior_samples` (or the length of the library
you pass in) becomes the most it will draw, and `metadata["n_prior_samples"]` records
how many it actually drew. A weakly constrained source stops after a chunk or two,
while a well-constrained one uses the whole budget and warns you that it came up
short. The returned samples are an exact rejection sample of the library that was
drawn, so the usual caveat applies: a small library may never have sampled near the
peak, so check the under-resolution warning.

Prior library backend
: Use an in-memory `Samples` library when it fits in RAM. `make_prior_cache` writes a
library larger than RAM to an HDF5 file and `run_with_samples` streams it back in
contiguous slices. The streaming penalty is small on CPU and substantial on GPU, where
the device finishes a batch faster than the disk can feed it.

Prior library size $M$
: Two things scale differently with $M$, so decide which one you need. Point estimates
(e.g., the best-fitting period, or whether a source is recovered at all) improve with
$M$ until the prior and the data set the answer. Past that point, ten times the samples
buys very little. The effective sample size keeps growing roughly linearly with $M$, so
if you need posterior *widths* rather than point estimates, a larger library will help.
In general, we recommend doing an initial run with a smaller prior library and then
refining the sampling for sources that are recovered poorly.

Period prior width
: Every decade of period the prior covers costs sampling density in the decades that
matter. Narrowing the period prior is usually the cheapest speedup available: in our own
tests with *Gaia* data, cutting the range from about eight decades to four bought about
as much period accuracy as a tenfold larger library, at the cost of the small fraction
of systems that fell outside the narrower range.

Selection policy
: Instead of doing rejection sampling, we recommend passing `top_k=k` (the number of rows
to keep) to `RejectionSampler.run` for population work. It returns a fixed number of rows per source, so
results form a rectangular table. And one can always post-process the `top_k` output to
get the same results as rejection sampling.


## Making it right

Running with `top_k=k` does not accept or reject samples. It evaluates the marginal
likelihood for every prior draw in the library and keeps the `k` draws with the largest
importance weights. The rows you get back are therefore not equal-weight posterior
samples: a row's weight says how much of the posterior that row represents, and rows in
one source's output routinely differ by many orders of magnitude in weight (especially
for well-constrained sources).

However, be aware that the weights are normalized over the whole library, not over the
`k` rows you got back. They sum to `weight_captured`, the fraction of the posterior mass
your `k` rows captured, which is below 1 and can be far below it. Every average over the
returned samples has to renormalize. For example, the posterior mean of a function $f$
is

$$ \Sigma_k w_k \, f / \Sigma_k w_k $$

and not $\Sigma w f$.

When you plot weighted samples, color them by $\ln(w/w_\text{best})$ and cut on
cumulative weight rather than drawing all `k` rows.
`top_k=k` keeps the top `k` draws by rank, so a source with an effective sample size
of a few has a handful of rows carrying essentially all of the mass while the rest are
prior draws that happened to rank highest.
Drawn with equal visual weight, these rows show the prior more than the posterior.

### ESS is a resolution diagnostic, not a quality metric

`ln_Z_int_ess` is the effective sample size of the importance weights.
It counts how many library draws actually contribute to the evidence integral, which
answers one question: did the library resolve this posterior?
It does not say whether the orbit is well determined itself.

For a strongly detected system, ESS near 1 is expected.
The $\Delta\chi^2$ between the best library draw and the second best can be hundreds, so
tightening a prior or reparameterizing does not change the ESS much.
For these cases, we recommend following up the rejection sampling with a local MCMC
(i.e. use `NumpyroSampler`).

### Calibrate your uncertainties rather than fitting a jitter

Reported per-epoch uncertainties are often smaller than the true scatter.
*Gaia* is a good example: the published formal error omits some calibration terms, so
the ratio $r = \sigma_\text{true}/\sigma_\text{reported}$ has a median above 1 and a
long tail.
If you are running on hundreds of thousands to millions of sources, we recommend
calibrating $r$ before sampling instead of letting a fitted jitter absorb it.

Fitting a jitter parameter is expensive for three reasons.
First, it is a nonlinear parameter, so it uses up some of the resolution of the prior
library.
Second, it competes with the orbit model,
because an orbit the library cannot match exactly is cheaper to explain as excess
noise, which drives solutions to the edges of the prior.
Lastly, the uncertainty inflation often varies from source to source, so the jitter
prior has to be absolute and wide enough for the whole catalog, which wastes resolution
on individual stars.
