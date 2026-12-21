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
correspondingly slower, and `ThieleInnesGaiaAstrometry` integrates its exact
orientation prior numerically (about 4·10³ quadrature nodes) per sample on top of that.
We recommend benchmarking your own hardware and model on sources in your dataset that
span the range of epoch counts.

### Choosing an astrometric parameterization

`ThieleInnesGaiaAstrometry` and `StandardGaiaAstrometry` put the same prior on the
orbit and give the same evidence, so the choice between them is about speed. What
matters is the time it takes to reach the effective sample size you need, not the cost
of one likelihood call, and the two trade off differently depending on the sampler.

With the rejection sampler, the Thiele-Innes parameterization should usually win.
`StandardGaiaAstrometry` samples the three orientation angles $(\omega, \Omega, \cos i)$
in addition to the period, eccentricity, and phase. Once the data pin down each angle
to some fraction of its range, the acceptance rate drops by roughly the product of
those fractions, which for a detected orbit is orders of magnitude. The Thiele-Innes
parameterization marginalizes the angles analytically, so it avoids that loss, at the
cost of a likelihood call that is about 15 times slower (it integrates the exact
orientation prior numerically). That cost matters most when nearly every draw is
accepted anyway (e.g., weak signals or non-detections), but then you also need few
draws.

With NUTS, the extra dimensions cost much less, so the per-call cost weighs more and
`StandardGaiaAstrometry` can be faster per step for a well-detected orbit. On the other
hand, its angles have the $(\omega + \pi, \Omega + \pi)$ mirror mode and, near face-on,
a ridge along which only $\omega + \Omega$ is constrained, and NUTS does not move
between such modes well. The Thiele-Innes parameterization has neither problem.

`AugmentedThieleInnesGaiaAstrometry` sits between the two. It has the same prior
again, but it samples the two variables of the orientation prior's scale mixture
instead of integrating them, so its likelihood is as cheap as the plain linear
marginalization, at the cost of five sampled parameters instead of three. Those two
extra parameters are broad unless the orbit is much larger than the prior scale
`sigma_a0` sets, so for weak and moderate signals they should cost the rejection
sampler little. We have not yet benchmarked the three against each other on time to a
fixed ESS, so if speed matters for your data set, it is worth trying them on a few
representative sources.

`ThieleInnesGaiaAstrometry(orientation_prior="gaussian")` skips the numerical
integration and is as fast as the plain linear marginalization, but it then uses
independent Gaussian priors on the four Thiele-Innes constants, which is a different
prior on the physical orbit. The difference is largest exactly where the prior matters:
weak signals, evidence comparisons, and short periods, where it pulls the period
posterior to the shortest periods allowed (see the
{doc}`astrometry parameterizations tutorial <tutorials/astrometry/1-parameterizations>`).
It is fine for a quick look or a period search on data with a clear signal.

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
reasonable place to start. In our measurements (see {doc}`benchmarks`) it barely matters
on GPU, since the device is already saturated at much smaller batches, and is worth a
factor of roughly 1.5 to 2 on a single CPU core.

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
results form a rectangular table and the `jax.vmap` over the conditional-linear solve is
traced once instead of once per distinct acceptance count. And one can always
post-process the `top_k` output to get the same results as rejection sampling.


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
