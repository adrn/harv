# Outlier mixture model

This note derives the likelihood that `harv` uses when a model includes the
`OutlierMixture` extension, and shows that the rejection sampler still returns exact
posterior samples even though the marginal likelihood can then only be estimated.
We follow the notation of the harv paper ([arXiv:2611.35085][arxiv-link]), in particular
Section 3.1 for marginalizing over the linear parameters and Section 3.3 for the
rejection sampler.
Symbols that are new here are defined where they are first used.

In code, the outlier fraction $f_\mathrm{out}$ is the `outlier_fraction` parameter that
`OutlierMixture` declares (its prior goes in `extension_priors`), the outlier scale
$s_\mathrm{out}$ is the extension's fixed `scale`, and the flags $\boldsymbol{b}$ travel
in the values dict as `outlier_flag`.
`RejectionSampler` uses the estimate of Sections 3 to 5, `NumpyroSampler` supports the
model with `marginalized=False` (Section 8), and `outlier_probability` returns the
responsibilities of Section 5 (see the specification, §`OutlierMixture`).


## 1. The mixture likelihood

We have $N$ measurements $y_n$ of one data type for one source, and a model prediction
$\mathbf{X}(\boldsymbol{\theta})\,\boldsymbol{\beta}$ that is linear in the $Q$
parameters $\boldsymbol{\beta}$ and nonlinear in the parameters $\boldsymbol{\theta}$.
We assume that the noise is independent between measurements, so that the data
covariance matrix $\mathbf{C}$ is diagonal with entries $c_n$ (which include any jitter
term).
Real data sets often contain a small fraction of measurements that are far from the
model prediction for reasons the noise model does not capture, such as a blended or
otherwise corrupted transit in *Gaia* epoch astrometry.
We model these with a mixture: each measurement is drawn either from the usual Gaussian
or, with probability $f_\mathrm{out}$, from a much broader Gaussian centered on the
same prediction,

$$
p(y_n \mid \boldsymbol{\theta}, \boldsymbol{\beta}) =
  (1 - f_\mathrm{out})\,
    \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\, c_n)
  + f_\mathrm{out}\,
    \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\,
      c_n + s_\mathrm{out}^2)
  \quad ,
$$ (outlier-mixture)

where $\boldsymbol{x}_n^\mathsf{T}$ is row $n$ of $\mathbf{X}$, $f_\mathrm{out}$ is the
*outlier fraction*, and $s_\mathrm{out}$ is the *outlier scale*.
This is the mixture model for "good" and "bad" data of Hogg, Bovy & Lang (2010,
Section 5), with the bad component centered on the model prediction (we explain this
choice in Section 7).
We treat $f_\mathrm{out}$ as one of the nonlinear parameters $\boldsymbol{\theta}$,
with its own prior pdf, and $s_\mathrm{out}$ as a fixed constant.

It is convenient to write the mixture with an explicit indicator, or *flag*,
$b_n \in \{0, 1\}$ for each measurement, with $b_n = 1$ if measurement $n$ is an
outlier:

$$
p(b_n \mid f_\mathrm{out}) = f_\mathrm{out}^{\,b_n}\,(1 - f_\mathrm{out})^{1 - b_n}
  \quad , \quad
p(y_n \mid \boldsymbol{\theta}, \boldsymbol{\beta}, b_n) =
  \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\,
    c_n + b_n\,s_\mathrm{out}^2)
  \quad .
$$ (flags)

Summing over $b_n \in \{0, 1\}$ gives back Equation {eq}`outlier-mixture`.
The likelihood of all $N$ measurements is the product of Equation
{eq}`outlier-mixture` over $n$, and expanding this product of sums gives a sum over all
$2^N$ flag vectors $\boldsymbol{b}$,

$$
p(\boldsymbol{y} \mid \boldsymbol{\theta}, \boldsymbol{\beta}) =
  \sum_{\boldsymbol{b}} p(\boldsymbol{b} \mid f_\mathrm{out})\,
    \mathcal{N}(\boldsymbol{y} \mid \mathbf{X}\,\boldsymbol{\beta},\,
      \mathbf{C}_{\boldsymbol{b}})
  \quad , \quad
\mathbf{C}_{\boldsymbol{b}} = \mathbf{C} + s_\mathrm{out}^2\,\mathrm{diag}(\boldsymbol{b})
  \quad ,
$$ (flag-sum)

where $p(\boldsymbol{b} \mid f_\mathrm{out}) = \prod_n p(b_n \mid f_\mathrm{out})$.
Each term is a Gaussian in $\boldsymbol{\beta}$, but the sum is not.
The marginalization in Section 3.1 of the harv paper requires a likelihood that is
Gaussian in $\boldsymbol{\beta}$, so it does not apply to Equation {eq}`flag-sum`
directly.
This holds for any $0 < f_\mathrm{out} < 1$ and for any choice of outlier distribution:
the model prediction is still linear in $\boldsymbol{\beta}$, but the likelihood is a
mixture of $2^N$ Gaussians in $\boldsymbol{\beta}$.

With correlated noise (e.g., a Gaussian process), Equations {eq}`flag-sum` and
{eq}`marginal-sum` below still hold, but Equation {eq}`outlier-mixture` and the
per-measurement quantities in Sections 5 and 8 do not factorize, and `harv` does not
support that combination.
For a joint model of several data types, each data type with an outlier component has
its own flags, $\mathbf{C}_{\boldsymbol{b}}$ is block diagonal, and nothing below
changes.


## 2. The marginal likelihood is a sum over flags

For a fixed flag vector $\boldsymbol{b}$, each term of Equation {eq}`flag-sum` is the
linear model of the harv paper with $\mathbf{C}$ replaced by $\mathbf{C}_{\boldsymbol{b}}$.
The integral over $\boldsymbol{\beta}$ of each term is therefore the usual marginal
likelihood, and because the sum over $\boldsymbol{b}$ is finite, it commutes with the
integral:

$$
\mathcal{G}(\boldsymbol{\theta}) \equiv p(\boldsymbol{y} \mid \boldsymbol{\theta}) =
  \int \mathrm{d}\boldsymbol{\beta}\,
    p(\boldsymbol{\beta} \mid \boldsymbol{\theta})\,
    p(\boldsymbol{y} \mid \boldsymbol{\theta}, \boldsymbol{\beta}) =
  \sum_{\boldsymbol{b}} p(\boldsymbol{b} \mid f_\mathrm{out})\,
    \mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b})
  \quad ,
$$ (marginal-sum)

where

$$
\mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b}) =
  \mathcal{N}(\boldsymbol{y} \mid \mathbf{X}\,\boldsymbol{\mu},\,
    \mathbf{C}_{\boldsymbol{b}} + \mathbf{X}\,\boldsymbol{\Lambda}\,\mathbf{X}^\mathsf{T})
$$ (marginal-given-flags)

is the marginal likelihood of the harv paper evaluated with $\mathbf{C}_{\boldsymbol{b}}$.
The same is true for truncated or mixture prior pdfs over $\boldsymbol{\beta}$, which
change how each $\mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b})$ is computed but not
Equation {eq}`marginal-sum`.
For a fixed $\boldsymbol{b}$, the conditional posterior pdf over $\boldsymbol{\beta}$ is
also the usual Gaussian, $\mathcal{N}(\boldsymbol{\beta} \mid \boldsymbol{a}_{\boldsymbol{b}},
\mathbf{A}_{\boldsymbol{b}})$, with $\boldsymbol{a}_{\boldsymbol{b}}$ and
$\mathbf{A}_{\boldsymbol{b}}$ computed with $\mathbf{C}_{\boldsymbol{b}}$ in place of
$\mathbf{C}$.

Equation {eq}`marginal-sum` is exact, but it has $2^N$ terms, each with a different
covariance matrix, so it is only practical for small $N$.
We use it for that purpose in the test suite.


## 3. An unbiased estimate of the marginal likelihood

Equation {eq}`marginal-sum` is an expectation over the prior pmf of the flags, so we
can estimate it by importance sampling.
Let $\pi(\boldsymbol{b} \mid \boldsymbol{\theta})$, the *proposal*, be any pmf over flag
vectors that is nonzero for every $\boldsymbol{b}$.
It may depend on the data and on $\boldsymbol{\theta}$.
We draw one flag vector $\boldsymbol{b} \sim \pi(\boldsymbol{b} \mid \boldsymbol{\theta})$
and compute

$$
\hat{\mathcal{G}}(\boldsymbol{\theta}) =
  \frac{p(\boldsymbol{b} \mid f_\mathrm{out})\,\mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b})}
    {\pi(\boldsymbol{b} \mid \boldsymbol{\theta})}
  \quad .
$$ (estimator)

Its expectation over the proposal is

$$
\mathrm{E}_\pi\!\left[\hat{\mathcal{G}}(\boldsymbol{\theta})\right] =
  \sum_{\boldsymbol{b}} \pi(\boldsymbol{b} \mid \boldsymbol{\theta})\,
    \frac{p(\boldsymbol{b} \mid f_\mathrm{out})\,\mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b})}
      {\pi(\boldsymbol{b} \mid \boldsymbol{\theta})}
  = \mathcal{G}(\boldsymbol{\theta})
  \quad ,
$$ (unbiased)

so $\hat{\mathcal{G}}$ is an unbiased estimate of the marginal likelihood for any
proposal with full support.
It is unbiased in $\hat{\mathcal{G}}$, not in $\ln\hat{\mathcal{G}}$: by Jensen's
inequality, $\ln\hat{\mathcal{G}}$ underestimates $\ln\mathcal{G}$ on average.
The rejection sampler only uses $\hat{\mathcal{G}}$ itself, so this does not matter.

We use a proposal built from a probability $\rho_n$ for each measurement, mixed with
the prior pmf over the flags,

$$
\pi(\boldsymbol{b} \mid \boldsymbol{\theta}) =
  (1 - \alpha) \prod_{n=1}^{N} \rho_n^{\,b_n}\,(1 - \rho_n)^{1 - b_n}
  + \alpha\, p(\boldsymbol{b} \mid f_\mathrm{out})
  \quad ,
$$ (proposal)

with $0 < \alpha < 1$.
The prior component makes $\pi$ nonzero for every $\boldsymbol{b}$ whenever
$0 < f_\mathrm{out} < 1$, whatever the $\rho_n$.
To draw from it, we draw from the prior component with probability $\alpha$ and from
the product of Bernoulli pmfs otherwise, but we always evaluate the full mixture in
Equation {eq}`estimator`.
In code we also clip each $\rho_n$ to $[\epsilon, 1 - \epsilon]$ so that the logarithms
stay finite.
We describe how we choose the $\rho_n$ and $\alpha$ in Section 5, but the estimate is
unbiased for any choice.


## 4. Rejection sampling with an unbiased estimate

We now run the rejection sampler of Section 3.3 of the harv paper with
$\hat{\mathcal{G}}_j = \hat{\mathcal{G}}(\boldsymbol{\theta}_j)$ in place of
$\mathcal{G}_j$.
For each prior sample $\boldsymbol{\theta}_j$ (which now includes $f_\mathrm{out}$), we
draw a flag vector $\boldsymbol{b}_j \sim \pi(\boldsymbol{b} \mid \boldsymbol{\theta}_j)$
independently of the other samples, compute $\hat{\mathcal{G}}_j$, choose a random
number $u_j$ uniformly between 0 and $\hat{\mathcal{G}}_\mathrm{max}$, and reject the
sample if $\hat{\mathcal{G}}_j < u_j$.

Suppose for now that $\hat{\mathcal{G}}_\mathrm{max}$ is an upper bound on every
$\hat{\mathcal{G}}_j$.
A sample then survives with probability
$\hat{\mathcal{G}}_j / \hat{\mathcal{G}}_\mathrm{max}$, so the pdf of a surviving pair
$(\boldsymbol{\theta}, \boldsymbol{b})$ is proportional to

$$
p(\boldsymbol{\theta})\,\pi(\boldsymbol{b} \mid \boldsymbol{\theta})\,
  \hat{\mathcal{G}}(\boldsymbol{\theta})
  = p(\boldsymbol{\theta})\,p(\boldsymbol{b} \mid f_\mathrm{out})\,
    \mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b})
  \propto p(\boldsymbol{\theta}, \boldsymbol{b} \mid \boldsymbol{y})
  \quad .
$$ (joint-accept)

The proposal cancels.
It changes which flag vectors are drawn, but not the distribution of the samples that
survive.
The surviving pairs are therefore independent samples from the joint posterior pdf over
the nonlinear parameters and the flags, and summing over $\boldsymbol{b}$ shows that
the surviving $\boldsymbol{\theta}_j$ are samples from
$p(\boldsymbol{\theta} \mid \boldsymbol{y})$, as in the Gaussian case.
For each surviving sample, we then draw the linear parameters from
$\mathcal{N}(\boldsymbol{\beta} \mid \boldsymbol{a}_{\boldsymbol{b}_j},
\mathbf{A}_{\boldsymbol{b}_j})$, using the same flags $\boldsymbol{b}_j$ that the
sample survived with.
This gives a sample from $p(\boldsymbol{\theta}, \boldsymbol{b}, \boldsymbol{\beta} \mid
\boldsymbol{y})$, and dropping $\boldsymbol{b}$ gives a sample from
$p(\boldsymbol{\theta}, \boldsymbol{\beta} \mid \boldsymbol{y})$ under the mixture
likelihood of Equation {eq}`outlier-mixture`.
This is the rejection sampling analog of pseudo-marginal MCMC (Beaumont 2003; Andrieu &
Roberts 2009), and the argument is simpler here because the prior samples are
independent.

The prior samples are drawn from the prior pdf as before, so the samples have the
support of the prior, and the proposal does not change it.
What the proposal does change is the efficiency.
As with $\mathcal{G}_\mathrm{max}$ in the Gaussian case, in practice
$\hat{\mathcal{G}}_\mathrm{max}$ is the largest value over the $J$ prior samples rather
than a true upper bound.
Noise in $\hat{\mathcal{G}}$ makes this maximum larger than $\mathcal{G}_\mathrm{max}$
would be, so fewer samples survive.
The samples that set $\hat{\mathcal{G}}_\mathrm{max}$ are rare, large overestimates at
values of $\boldsymbol{\theta}$ a little below the maximum of $\mathcal{G}$, so this
loss is set by the upper tail of $\hat{\mathcal{G}} / \mathcal{G}$ over the $J$ prior
samples rather than by its typical variance.
The prior component of the proposal bounds that tail (Section 5).
A poor proposal at some $\boldsymbol{\theta}$ therefore makes the estimate noisier
there, not biased.


## 5. Choosing the proposal

The variance of $\hat{\mathcal{G}}(\boldsymbol{\theta})$ vanishes when the proposal is
the posterior pmf over the flags,

$$
\pi(\boldsymbol{b} \mid \boldsymbol{\theta}) =
  p(\boldsymbol{b} \mid \boldsymbol{\theta}, \boldsymbol{y}) =
  \frac{p(\boldsymbol{b} \mid f_\mathrm{out})\,\mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b})}
    {\mathcal{G}(\boldsymbol{\theta})}
  \quad ,
$$ (optimal-proposal)

because then $\hat{\mathcal{G}}(\boldsymbol{\theta}) = \mathcal{G}(\boldsymbol{\theta})$
for every $\boldsymbol{b}$.
In general, $\hat{\mathcal{G}} / \mathcal{G} = p(\boldsymbol{b} \mid \boldsymbol{\theta},
\boldsymbol{y}) / \pi(\boldsymbol{b} \mid \boldsymbol{\theta})$, so the variance is set
by how well the proposal matches the posterior pmf over the flags.

Given $\boldsymbol{\beta}$, the flags are independent, and the posterior probability
that measurement $n$ is an outlier (its *responsibility*) is

$$
r_n(\boldsymbol{\theta}, \boldsymbol{\beta}) =
  \frac{f_\mathrm{out}\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\,
        c_n + s_\mathrm{out}^2)}
    {f_\mathrm{out}\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\,
        c_n + s_\mathrm{out}^2)
     + (1 - f_\mathrm{out})\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\, c_n)}
  \quad .
$$ (responsibility)

Once $\boldsymbol{\beta}$ is marginalized, the flags are coupled through
$\boldsymbol{\beta}$, but only weakly when the data constrain $\boldsymbol{\beta}$ well
at the given $\boldsymbol{\theta}$.
We therefore build the $\rho_n$ from responsibilities evaluated near the mode of the
conditional posterior pdf over $\boldsymbol{\beta}$, in three steps, and mix the result
with the prior pmf.
Each step fixes a way in which a simpler choice fails.

First, we find a fit that the outliers do not dominate.
The conditional mean with no outliers, $\boldsymbol{a}_{\boldsymbol{0}}$, is a poor
starting point: a single gross outlier can pull it far enough that the residual of
every measurement exceeds the threshold of Section 7.
All of the responsibilities are then close to one, and the expectation-maximization
(EM) algorithm for the mode of the conditional posterior pdf cannot move.
The EM step recomputes the conditional mean with the covariance matrix
$\mathrm{diag}(1/\gamma_n)$, where

$$
\gamma_n = \frac{1 - r_n}{c_n} + \frac{r_n}{c_n + s_\mathrm{out}^2}
$$ (em-weights)

is the expected inverse variance of measurement $n$.
When every $r_n$ is close to one, every $\gamma_n$ is close to
$1 / (c_n + s_\mathrm{out}^2)$ and the step returns the same fit.
The weights of the mixture stop decreasing once a residual passes the threshold, so EM
cannot tell an inlier that the outlier has pulled away from the fit from the outlier
itself.
We instead start from $\boldsymbol{a}_{\boldsymbol{0}}$ and recompute the conditional
mean three times with the covariance matrix $\mathrm{diag}(c_n + e_n^2)$, where $e_n$
is the residual of measurement $n$ at the previous fit.
This is iteratively reweighted least squares for a Cauchy likelihood.
The effective inverse variance $1 / (c_n + e_n^2)$ keeps decreasing as the residual
grows, so the measurements farthest from the fit lose influence at every iteration.

Second, we compute the responsibilities at this fit and take one EM step, which gives a
conditional mean $\hat{\boldsymbol{a}}$ and covariance matrix $\hat{\mathbf{A}}$ under
the covariance matrix $\mathrm{diag}(1/\gamma_n)$.

Third, we compute each $\rho_n$ from the leave-one-out predictive pdf of $y_n$ rather
than from its residual.
A measurement with high leverage pulls the fit toward itself, so its residual is small
whether or not it is an outlier.
In the extreme, a fit with $Q$ linear parameters can pass exactly through $Q$
measurements.
Let $v_n = 1/\gamma_n$, $e_n = y_n - \boldsymbol{x}_n^\mathsf{T} \hat{\boldsymbol{a}}$,
and $h_n = \boldsymbol{x}_n^\mathsf{T} \hat{\mathbf{A}}\, \boldsymbol{x}_n$.
Removing measurement $n$ from the fit is a rank-one downdate, which gives a conditional
mean $\hat{\boldsymbol{a}}_{-n}$ with

$$
y_n - \boldsymbol{x}_n^\mathsf{T} \hat{\boldsymbol{a}}_{-n} = \frac{e_n\, v_n}{v_n - h_n}
  \quad , \quad
q_n \equiv \boldsymbol{x}_n^\mathsf{T} \hat{\mathbf{A}}_{-n}\, \boldsymbol{x}_n
  = \frac{h_n\, v_n}{v_n - h_n}
  \quad ,
$$ (loo)

and we set

$$
\rho_n =
  \frac{f_\mathrm{out}\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \hat{\boldsymbol{a}}_{-n},\,
        c_n + q_n + s_\mathrm{out}^2)}
    {f_\mathrm{out}\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \hat{\boldsymbol{a}}_{-n},\,
        c_n + q_n + s_\mathrm{out}^2)
     + (1 - f_\mathrm{out})\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \hat{\boldsymbol{a}}_{-n},\,
        c_n + q_n)}
  \quad .
$$ (loo-responsibility)

This is the posterior probability that $b_n = 1$ given the other measurements, with
their flags replaced by their expected inverse variances $\gamma_m$.
Gross outliers have $\rho_n$ close to one, and measurements near the prediction have
$\rho_n \approx f_\mathrm{out}\,\sqrt{c_n + q_n} / [(1 - f_\mathrm{out})\,s_\mathrm{out}]$,
which is small.
A measurement that the fit passes through exactly has $h_n \to v_n$ and a large $q_n$,
which gives it an uninformative $\rho_n$ instead of a confident zero.

Finally, we mix in the prior pmf as in Equation {eq}`proposal`.
A product of Bernoulli pmfs cannot represent correlated flags.
For example, when two measurements taken close together in time disagree, the data
say that one of them is an outlier but not which.
If the fit has settled on one of them, the product almost never proposes the other.
Wherever the product puts a probability of order $\epsilon^k$ on a flag vector with
appreciable posterior probability, the estimate is too large by a factor of up to
$\epsilon^{-k}$ when that vector is drawn.
With the prior component, $\pi(\boldsymbol{b} \mid \boldsymbol{\theta}) \geq \alpha\,
p(\boldsymbol{b} \mid f_\mathrm{out})$, so
$\hat{\mathcal{G}} \leq \mathcal{G}(\boldsymbol{\theta}, \boldsymbol{b}) / \alpha$ for
every $\boldsymbol{b}$.
We use $\alpha = 0.05$.
The draws from the prior component almost always give a negligible
$\hat{\mathcal{G}}$, so its cost is a loss of about a fraction $\alpha$ of the samples.

This costs six linear solves per prior sample ($\boldsymbol{a}_{\boldsymbol{0}}$, three
robust refits, one EM refit, and the marginal likelihood at the drawn flags), against
one for the Gaussian case.

We tested this proposal against the exact sum in Equation {eq}`marginal-sum`,
enumerating all $2^N$ flag vectors, on simulated radial velocities with one outlier.
With $N = 12$, rejection sampling with $\hat{\mathcal{G}}$ and with $\mathcal{G}$
accepted nearly the same prior samples out of $3.4 \times 10^7$, and the outlier
probabilities agreed to within 0.01.
With $N = 5$, the posterior pdfs also agreed (two-sample Kolmogorov-Smirnov $p > 0.3$
for every parameter), but with $f_\mathrm{out} \sim \mathrm{Beta}(1, 5)$,
$\hat{\mathcal{G}}_\mathrm{max}$ was $e^{1.8}$ times the exact maximum, so about six
times fewer samples survived (Section 4).
At the same $N = 5$, a proposal without the robust start (one EM step from
$\boldsymbol{a}_{\boldsymbol{0}}$) underestimated $\mathcal{G}$ by more than a factor of $e^5$ at 99% of
the highest-likelihood $\boldsymbol{\theta}$, and the proposal without the prior
component had a median relative variance $\mathrm{Var}(\hat{\mathcal{G}} / \mathcal{G})$
of 79, against 0.05 with it.


## 6. Weights, evidence, and outlier probabilities

The other quantities that the rejection sampler reports carry over with
$\hat{\mathcal{G}}_j$ in place of $\mathcal{G}_j$.
The average $\frac{1}{J}\sum_j \hat{\mathcal{G}}_j$ is an unbiased estimate of the
evidence, because each $\hat{\mathcal{G}}_j$ is an unbiased estimate of
$\mathcal{G}(\boldsymbol{\theta}_j)$ and the $\boldsymbol{\theta}_j$ are samples from
the prior pdf.
The importance weights $w_j$ and the effective sample size $J_\mathrm{eff}$ (harv paper,
Section 3.3) are computed from the estimates, so noise in $\hat{\mathcal{G}}$ lowers
$J_\mathrm{eff}$ in the same way that an under-resolved prior does.
When the sampler returns a fixed number of samples, it selects the prior samples with
the largest $\hat{\mathcal{G}}_j$ and weights them by $w_j$.

The posterior probability that measurement $n$ is an outlier is

$$
P(b_n = 1 \mid \boldsymbol{y}) =
  \int \mathrm{d}\boldsymbol{\theta}\,\mathrm{d}\boldsymbol{\beta}\,
    p(\boldsymbol{\theta}, \boldsymbol{\beta} \mid \boldsymbol{y})\,
    r_n(\boldsymbol{\theta}, \boldsymbol{\beta})
  \quad ,
$$ (outlier-probability)

which we estimate by averaging $r_n$ (Equation {eq}`responsibility`) over the returned
samples (weighted by $w_j$ when the sampler returns a fixed number of samples).
This is a Rao-Blackwellized estimate: it has lower variance than averaging the sampled
flags, and it does not require storing them.


## 7. The outlier component

Two choices remain: where to center the outlier component and how broad to make it.

A natural alternative to Equation {eq}`outlier-mixture` is an outlier distribution that
does not depend on $\boldsymbol{\beta}$, for example a broad Gaussian centered on the
systemic velocity or on the reference position.
Equations {eq}`marginal-sum` through {eq}`joint-accept` hold for that choice too (the
flagged measurements simply drop out of the integral over $\boldsymbol{\beta}$), but it
classifies outliers poorly.
For this distribution to assign appreciable probability to every measurement, its width
must exceed the full range of the model prediction.
For astrometry, the prediction includes the parallax and proper motion, which move the
source by many times the measurement uncertainties over the *Gaia* mission.
For radial velocities with a semi-amplitude much larger than the uncertainties, it
includes the orbit.
A measurement that is 10$\sigma$ from the prediction is then much more probable under
the inlier component than under an outlier component that has to stretch over the whole
signal, so moderate outliers are never classified as outliers.
Centering the outlier component on the model prediction avoids this.

A measurement has $r_n = 1/2$ when the two components of Equation
{eq}`outlier-mixture` have equal density, which happens at

$$
\frac{(y_n - \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta})^2}{c_n} =
  \left(1 + \frac{c_n}{s_\mathrm{out}^2}\right)
  \left[2\ln\frac{1 - f_\mathrm{out}}{f_\mathrm{out}}
    + \ln\left(1 + \frac{s_\mathrm{out}^2}{c_n}\right)\right]
  \quad .
$$ (threshold)

For $s_\mathrm{out} \gg \sqrt{c_n}$ this becomes
$|y_n - \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta}| / \sqrt{c_n} \approx
\sqrt{2\ln[(s_\mathrm{out}/\sqrt{c_n})(1 - f_\mathrm{out})/f_\mathrm{out}]}$, so the
threshold depends only logarithmically on $s_\mathrm{out}$.
For $f_\mathrm{out} = 0.05$, it is 3.3$\sigma$ for $s_\mathrm{out} = 10\sigma$ and
3.9$\sigma$ for $s_\mathrm{out} = 100\sigma$.
Measurements well beyond the threshold are classified as outliers almost regardless of
the exact value of $s_\mathrm{out}$, so we fix it rather than sample it, which would
add a parameter that is poorly constrained whenever there are few outliers.

The prior pdf over $f_\mathrm{out}$ matters most when $N$ is close to the number of
parameters.
Flagging a measurement that the model fits well costs a factor of about
$f_\mathrm{out} \sqrt{c_n} / [(1 - f_\mathrm{out})\, s_\mathrm{out}]$ in the likelihood
(the ratio of the two components at zero residual), but it removes one constraint on
$\boldsymbol{\theta}$ and $\boldsymbol{\beta}$.
When the other measurements leave the parameters poorly constrained, the prior volume
that this frees can outweigh the cost.
In a test with $N = 5$ radial velocities and one outlier (the radial velocity model has
six parameters), the well-fit measurements had outlier probabilities of 0.15 to 0.38
with $f_\mathrm{out} \sim \mathrm{Beta}(1, 5)$ and 0.04 to 0.21 with
$\mathrm{Beta}(1, 20)$.
With $N = 12$, they were below 0.03 with either prior.
The same counting explains why an isolated discrepant measurement cannot be identified
as an outlier when $N$ is this small: some orbit almost always passes through all of
the measurements.
Only a measurement whose value the others predict (for example, one of two taken on the
same night) can be identified as an outlier.


## 8. The likelihood with explicit linear parameters

When the linear parameters are sampled explicitly (e.g., with NUTS and
`marginalized=False`), no estimate is needed.
Given $\boldsymbol{\beta}$, the flags are independent, so each one sums out on its own
and the log-likelihood is

$$
\ln p(\boldsymbol{y} \mid \boldsymbol{\theta}, \boldsymbol{\beta}) =
  \sum_{n=1}^{N} \ln\left[
    (1 - f_\mathrm{out})\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\, c_n)
    + f_\mathrm{out}\,
      \mathcal{N}(y_n \mid \boldsymbol{x}_n^\mathsf{T} \boldsymbol{\beta},\,
        c_n + s_\mathrm{out}^2)
  \right]
  \quad ,
$$ (explicit)

which is exact and differentiable with respect to $\boldsymbol{\theta}$,
$\boldsymbol{\beta}$, and $f_\mathrm{out}$.


## References

- Andrieu, C., & Roberts, G. O. 2009, The Annals of Statistics, 37, 697, "The
  pseudo-marginal approach for efficient Monte Carlo computations"
- Beaumont, M. A. 2003, Genetics, 164, 1139, "Estimation of population growth or
  decline in genetically monitored populations"
- Hogg, D. W., Bovy, J., & Lang, D. 2010, arXiv:1008.4686, "Data analysis recipes:
  Fitting a model to data"
- Price-Whelan, A. M., Hogg, D. W., Foreman-Mackey, D., & Rix, H.-W. 2017, ApJ, 837,
  20, "The Joker: A custom Monte Carlo sampler for binary-star and exoplanet radial
  velocity data"

<!-- LINKS -->

[arxiv-link]: https://arxiv.org/abs/2611.35085
