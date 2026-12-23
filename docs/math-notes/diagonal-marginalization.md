---
# Not public yet: rendered, but not linked from any page or listed in the docs search
# (docs/spec.md, "Publishing the math notes").
orphan: true
nosearch: true
myst:
  html_meta:
    robots: noindex
---

# Fast marginalization over linear parameters with independent errors

The rejection sampler in `harv` evaluates the likelihood for a very large number of prior samples.
For each one, it integrates (marginalizes) over the linear parameters of the model analytically (e.g., the RV semi-amplitude and systemic velocity).
When there are many observations, the cost of a likelihood evaluation is almost entirely in the steps that loop over the data: solving Kepler's equation at each time, and then doing the linear algebra for the marginalization.

This note derives the form of the marginalization that `harv` uses when the uncertainties of the observations are independent, which is implemented in `DiagonalMarginalizedLinear`.
The idea is that the data only enter the marginal likelihood through a small set of weighted sums.
Once we have those sums, the rest of the calculation has the size of the number of linear parameters, not the number of observations.
Nothing here is an approximation: this is the same Gaussian integral that `MarginalizedLinear` computes, with the terms arranged differently.

## Variables in this note

| Symbol | Meaning |
|---|---|
| $n, k$ | number of observations and number of linear parameters (typically $k = 2$ to 8) |
| $y$ | the observations, a vector of length $n$ |
| $m$ | a known offset, i.e. the part of the mean that does not depend on the linear parameters |
| $v$ | the variances of the observations, a vector of length $n$ |
| $W$ | the inverse variances as a diagonal matrix, $W = \mathrm{diag}(1/v)$ |
| $X$ | the design matrix, with shape $n \times k$, which depends on the nonlinear parameters |
| $\beta$ | the linear parameters, a vector of length $k$ |
| $\mu, s$ | the means and standard deviations of the Gaussian priors on $\beta$ |
| $D$ | the inverse prior variances as a diagonal matrix, $D = \mathrm{diag}(1/s^2)$ |
| $G, b_0, q_0$ | the weighted sums that summarize the data (Section 2) |
| $\Lambda$ | the inverse covariance matrix of $\beta$ given the data |

## 1. The marginal likelihood

At fixed values of the nonlinear parameters, the model is

$$
y = m + X \beta + \mathrm{noise} \quad ,
$$

where the noise is Gaussian with variances $v$, and the prior on $\beta$ is Gaussian with mean $\mu$ and variances $s^2$.
For example, for a radial velocity orbit the first column of $X$ is $\cos(\omega + f) + e\cos\omega$ at each time, the second column is all ones, and $\beta = (K, v_0)$.

The marginal likelihood is the integral over $\beta$ of the likelihood times the prior.
Since $y$ is a sum of Gaussian variables it is also Gaussian, so we could write down the answer immediately:

$$
p(y) = \mathcal{N}\left(y \mid m + X\mu, \; W^{-1} + X D^{-1} X^T\right) \quad .
$$

However, the covariance matrix here has shape $n \times n$ and is not diagonal, so evaluating this directly takes of order $n^3$ operations.
We can avoid this by doing the integral over $\beta$ explicitly instead.

### Completing the square

Define the offset of $\beta$ from the prior mean, $\delta = \beta - \mu$, and the residual of the data from the prior mean model, $r = y - m - X\mu$.
Then $-2$ times the log of the likelihood times the prior is, up to constants,

$$
\begin{aligned}
& (r - X\delta)^T W (r - X\delta) + \delta^T D \, \delta \\
&\qquad = r^T W r - 2 \, \delta^T X^T W r + \delta^T \left( X^T W X + D \right) \delta \quad .
\end{aligned}
$$

This is a quadratic function of $\delta$.
To simplify it, define

$$
\Lambda = X^T W X + D \quad , \qquad r_b = X^T W r \quad ,
$$

so that we can complete the square:

$$
r^T W r - r_b^T \Lambda^{-1} r_b
+ (\delta - \Lambda^{-1} r_b)^T \Lambda \, (\delta - \Lambda^{-1} r_b) \quad .
$$

The last term is the only one that contains $\delta$, and it is the exponent of a Gaussian with mean $\Lambda^{-1} r_b$ and covariance matrix $\Lambda^{-1}$.
This is the posterior on $\delta$, and its integral is $(2\pi)^{k/2} \, |\Lambda|^{-1/2}$.
Including the normalizations of the likelihood and the prior, we get

$$
\ln p(y) = -\frac{1}{2} \left[ r^T W r - r_b^T \Lambda^{-1} r_b
+ \ln|\Lambda| + \sum_{a=1}^{k} \ln s_a^2 + \sum_{i=1}^{n} \ln v_i + n \ln 2\pi \right] \quad .
$$

The only matrix we have to factorize is $\Lambda$, which has shape $k \times k$.
This is the same result as the $n \times n$ expression above.
The two are related by the Woodbury identity and the matrix determinant lemma.

## 2. Summarizing the data with sums

The expression above still uses the residual $r$, which is a vector of length $n$ that depends on the design matrix and the prior mean.
We can remove it by substituting $r = (y - m) - X\mu$ and expanding.
Everything can then be written in terms of three quantities:

$$
G = X^T W X \quad , \qquad
b_0 = X^T W (y - m) \quad , \qquad
q_0 = (y - m)^T W (y - m) \quad .
$$

These are a $k \times k$ matrix, a vector of length $k$, and a single number.
In terms of these,

$$
\begin{aligned}
\Lambda &= G + D \quad , \\
r_b &= b_0 - G\mu \quad , \\
r^T W r &= q_0 - 2 \mu^T b_0 + \mu^T G \mu \quad ,
\end{aligned}
$$

and the posterior on the linear parameters is a Gaussian with covariance matrix $\Lambda^{-1}$ and mean

$$
\mu + \Lambda^{-1} r_b = \Lambda^{-1} \left( D \mu + b_0 \right) \quad .
$$

In statistics, quantities like $G$, $b_0$, and $q_0$ are known as *sufficient statistics*: with the data variances fixed, they contain everything that the data say about $\beta$.

Because $W$ is diagonal, each entry is a single weighted sum over the observations,

$$
G_{ac} = \sum_{i=1}^{n} \frac{X_{ia} X_{ic}}{v_i} \quad , \qquad
b_{0,a} = \sum_{i=1}^{n} \frac{X_{ia} \, (y_i - m_i)}{v_i} \quad , \qquad
q_0 = \sum_{i=1}^{n} \frac{(y_i - m_i)^2}{v_i} \quad .
$$

Since $G$ is symmetric, there are $k(k+1)/2$ sums for $G$, $k$ for $b_0$, and one for $q_0$.
That is 6 sums for an RV orbit with $k = 2$, and 45 for a *Gaia* orbit with the Thiele-Innes constants and $k = 8$.

### Different priors with the same data

The prior does not appear in $G$, $b_0$, or $q_0$.
If the prior is a mixture of Gaussians with different means and widths, all of the members share the same sums, and only the $k \times k$ calculation has to be repeated for each one.
This is what `DiagonalMarginalizedLinear` does when the prior mean and width have a leading mixture axis.

A truncated Gaussian prior (e.g., a parallax that must be positive) also starts from the same place.
The correction for the truncation needs the marginal likelihood and the posterior mean and covariance for the prior without the truncation, and all of these follow from the sums.
`GeneralizedMarginalizedLinear` computes this correction.

## 3. Why this is faster

Both forms of the calculation take of order $n k^2$ operations, so counting operations does not explain the difference in run time.
What matters is how many times we have to go through arrays of length $n$ in memory.

The sampler evaluates a large batch of prior samples at once.
With the residual form, the design matrix for the whole batch is computed and stored, with shape (batch, $n$, $k$), and is then read again for each of the next steps: scaling by the uncertainties, multiplying to get $X^T W X$, computing the residual, and multiplying by the residual.
These arrays are often too big for the fast memory of the processor, so each pass is slow.

With the sums, each observation contributes one term to each sum, and that term does not depend on the other observations.
We can therefore compute one row of the design matrix, add its contributions to the running totals, and then forget it.
The compiler that JAX uses (XLA) does this automatically when it can, by *fusing* the sums into the loop that solves Kepler's equation.
The marginalization then adds little to the cost per observation.

Whether XLA fuses the operations depends on how the sums are written, even when the math is the same:

- `harv` writes each entry of $G$ and $b_0$ as its own sum over one pair of columns.
- Writing $G$ as a sum over an array with shape $(n, k, k)$ makes XLA store that array for the whole batch, which takes much more memory.
- Computing the residual $r$ mixes all $k$ columns of $X$ for each observation, and XLA then stops fusing.
  This is why we expand $r^T W r$ in Section 2 instead of computing it directly.

The number of sums grows as $k^2$.
For more than 8 linear parameters, this is no longer faster than a matrix multiplication, so `harv` goes back to `MarginalizedLinear`.

## 4. Rounding error

The expanded form is exact on paper, but computers store numbers with a relative precision of $\epsilon \approx 2 \times 10^{-16}$ (in double precision).
When we subtract two large numbers to get a small one, the absolute rounding error of the large numbers stays.

This happens in two places.
First, $r^T W r - r_b^T \Lambda^{-1} r_b$ is a difference of two numbers that are both large if the data are far from the prior mean model compared to their uncertainties.
Both forms of the calculation have this subtraction.
Second, the expanded form computes $r^T W r$ itself as a difference, $q_0 - 2\mu^T b_0 + \mu^T G \mu$.
If the prior mean is zero, the last two terms vanish and there is no additional error.
If it is not, the additional error in the log-likelihood is about

$$
\epsilon \, \mu^T G \mu \sim \epsilon \, n \left( \frac{|\mu|}{\sigma} \right)^2 \quad ,
$$

where $\sigma$ is the typical uncertainty of an observation.

As an extreme example, take 100 radial velocities with uncertainties of 0.5 m/s, and a prior on the systemic velocity with a mean of 30 km/s.
Then $\mu^T G \mu \approx 4 \times 10^{11}$, and the expected error is about $10^{-4}$.
We checked this case against exact rational arithmetic for a set of 10 trial periods, with data that have a systemic velocity of 30 km/s.
The table gives the largest error in $\ln p(y)$:

| Prior mean of $v_0$ | Residual form | Expanded form |
|---|---|---|
| 0 | $3 \times 10^{-5}$ | $6 \times 10^{-5}$ |
| 30 km/s | $5 \times 10^{-7}$ | $5 \times 10^{-5}$ |

With a prior mean of zero, both forms have a similar error, which comes from the first subtraction.
With a prior mean close to the true value, the residual form does better.
An error of $5 \times 10^{-5}$ in the log-likelihood changes the weight of a sample by 0.005%, which is much smaller than the sampling noise.

## 5. Derivatives

The rejection sampler only needs the value of the likelihood, but NUTS and the optimizer also need its gradient, and the NUTS mass matrix can use second derivatives.
Differentiating many separate sums automatically is slow, so we give JAX the derivatives of the sums directly.

Let a dot mean the derivative along some direction in parameter space.
From the product rule, and because $W$ is symmetric,

$$
\begin{aligned}
\dot{G} &= \dot{X}^T W X + \left( \dot{X}^T W X \right)^T + X^T \dot{W} X \quad , \\
\dot{b}_0 &= \dot{X}^T W r_0 + X^T \left( \dot{W} r_0 + W \dot{r}_0 \right) \quad , \\
\dot{q}_0 &= r_0^T \dot{W} r_0 + 2 \, r_0^T W \dot{r}_0 \quad ,
\end{aligned}
$$

where $r_0 = y - m$.
The term with $\dot{W}$ is needed when the variances depend on a parameter (e.g., an extra jitter term).

These are all matrix multiplications, which are fast to evaluate and to differentiate again.
They are exact derivatives of the sums in Section 2, and JAX combines them with the derivatives of the small $k \times k$ calculation using the chain rule.
We define them as forward-mode rules (`jax.custom_jvp`), because JAX can turn a forward-mode rule into a reverse-mode one, but not the other way around, and `jax.hessian` needs both.

When JAX computes a gradient it also computes the value with matrix multiplications.
This adds the same numbers in a different order, so the value can differ from a plain likelihood evaluation in the last few digits.

## 6. When the errors are not independent

If the noise is correlated (e.g., with a Gaussian process), the inverse covariance matrix $W$ is not diagonal.
All of the equations in Sections 1 and 2 still hold, except that $\sum_i \ln v_i$ becomes the log-determinant of the noise covariance matrix.
However, $G_{ac}$ is then a double sum over pairs of observations instead of a single sum, so an observation can no longer be processed on its own and then forgotten.
We also have to factorize the $n \times n$ noise covariance matrix, which takes of order $n^3$ operations and has to be repeated for each prior sample if the parameters of the Gaussian process vary.
In this case `harv` uses `MarginalizedLinear`.
