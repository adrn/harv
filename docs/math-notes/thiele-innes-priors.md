---
# Not public yet: rendered, but not linked from any page or listed in the docs search
# (docs/spec.md, "Publishing the math notes").
orphan: true
nosearch: true
myst:
  html_meta:
    robots: noindex
---

# Physical priors for linear orbit amplitudes

The rejection sampler in `harv` is feasible because orbit models are linear in some parameters (e.g., the Thiele-Innes constants or the radial velocity semi-amplitude).
The trick then is to, as much as possible, reduce the number of parameters that the sampler has to directly sample.
For astrometry, the parameterization that has the fewest nonlinear parameters is in terms of the Thiele-Innes constants, which are combinations of the size and orientation of the orbit and enter linearly into the model.
With the Thiele-Innes parameterization, only the period, eccentricity, and phase enter the orbit model nonlinearly.
For radial velocities, there is a similar parameterization in terms of period, eccentricity, phase, and the two linear parameters $(K\cos\omega, K\sin\omega)$.

For Gaussian noise, if the prior on the linear parameters is also Gaussian, we can marginalize over the linear parameters analytically and sample only the nonlinear parameters (e.g., the period, eccentricity, and phase).
However, we typically want to adopt a prior on these quantities that is physically motivated (i.e., isotropic in orientation angles and with an amplitude or size that scales with period).
If we adopt a Gaussian prior on these quantities as defined above (i.e. the Thiele-Innes constants or $(K\cos\omega, K\sin\omega)$), this corresponds to a weird and definitely not well-motivated prior on the size and orientation of the orbit.

This note explains how to use the analytic marginalization for these linear parameters while still adopting a physically motivated prior on the orbit size and orientation.
The idea is that the physical prior, while not Gaussian itself, can be written as an average of many Gaussians with different widths.
For any one of those Gaussians the analytic marginalization works as usual, so we then just have to average the results over the possible widths.

## Variables in this note

| Symbol | Meaning |
|---|---|
| $P, e$, phase | period, eccentricity, and orbital phase of pericenter |
| $f$ | true anomaly: the angle of the body along its orbit, measured from pericenter |
| $\omega, \Omega, i$ | argument of pericenter, position angle of the ascending node, inclination |
| $K$ | RV semi-amplitude |
| $a_0$ | angular semi-major axis of the orbit of the photocenter (the center of light, which is what *Gaia* measures) |
| $\sigma_K, \sigma_a$ | the widths (standard deviations) of the priors on $K$ and $a_0$ |
| $A, B, F, G$ | the Thiele-Innes constants, which are linear parameters |
| $z_+, z_-$ | the same four numbers, rearranged into two complex numbers that describe two circular motions (Section 3) |
| $U, V$ | two real numbers between 0 and 1 that set the widths of the Gaussians we average over (Section 4) |
| $m, S$ | the mean and covariance matrix of the linear parameters given the data (Section 1) |
| $Z$ | the evidence, or marginal likelihood, at a given $P, e$, and phase: the likelihood averaged over all values of the linear parameters, weighted by their prior |

The figure below shows how these are related for astrometry.

:::{figure} figures/variables.png
:alt: Diagram relating the variables. U and V, two real numbers, set the prior widths of z-plus and z-minus, two complex numbers, which map linearly to A, B, F, G, which are linearly related to the data. The period, eccentricity and phase set the shape of the linear terms. The size and orientation angles carry the same information as z-plus and z-minus.
:width: 100%

The variables of the astrometric model.
The linear parameters (pink) can be written as $z_\pm$ or as $A, B, F, G$, and both carry the
same information as the usual size and orientation of the orbit.
$U$ and $V$ describe the prior, not the orbit.
:::

## 1. The general idea

### Correcting the evidence for a different prior

Call the linear orbit parameters $\beta$, and let $L(\beta)$ be the likelihood at some fixed
values of the nonlinear parameters.
(There are other linear parameters, like the systemic velocity or the proper motion.
Their priors are the same throughout, so we can marginalize over them in the usual way and
leave them out here.)
We will use two priors: the physical prior $p(\beta)$ that we want, and a Gaussian
*reference* prior $p_\mathrm{ref}(\beta)$ that we can do the math with.

With the reference prior, everything is analytic.
The evidence is the likelihood averaged over the prior,

$$
Z_\mathrm{ref} = \int L(\beta) \, p_\mathrm{ref}(\beta) \, \mathrm{d}\beta \quad ,
$$

and Bayes' theorem gives the posterior, which is also a Gaussian, with some mean $m$ and
covariance matrix $S$:

$$
p_\mathrm{ref}(\beta \mid \mathrm{data})
= \frac{L(\beta) \, p_\mathrm{ref}(\beta)}{Z_\mathrm{ref}}
= \mathcal{N}(\beta \mid m, S) \quad .
$$

Here and below, $\mathcal{N}(x \mid \mu, \Sigma)$ is a Gaussian density in $x$ with mean
$\mu$ and covariance $\Sigma$.

The evidence we actually want has $p$ in place of $p_\mathrm{ref}$.
To get it, we multiply and divide by the reference prior, and then recognize the reference
posterior inside the integral:

$$
\begin{aligned}
Z &= \int L(\beta) \, p(\beta) \, \mathrm{d}\beta \\
&= \int L(\beta) \, p_\mathrm{ref}(\beta) \,
   \frac{p(\beta)}{p_\mathrm{ref}(\beta)} \, \mathrm{d}\beta \\
&= Z_\mathrm{ref} \int p_\mathrm{ref}(\beta \mid \mathrm{data}) \,
   \frac{p(\beta)}{p_\mathrm{ref}(\beta)} \, \mathrm{d}\beta \quad .
\end{aligned}
$$

In words: the evidence we want is the evidence we have, times a correction.
The correction is the ratio of the two priors, averaged over the values of $\beta$ that the
data allow.
If the data prefer amplitudes that the physical prior favors more than the reference does,
the evidence goes up, and otherwise it goes down.
This is exact, and it works for any reference prior that is nonzero everywhere the physical
prior is.

### Averaging over Gaussians

The remaining question is how to do that average.
Suppose that the physical prior can be built in two steps: first draw a number
$\lambda$ at random from some distribution $p(\lambda)$, then draw $\beta$ from a zero-mean
Gaussian whose width depends on $\lambda$.
The prior on $\beta$ is then an average of Gaussians,

$$
p(\beta) = \int p(\lambda) \, \mathcal{N}(\beta \mid 0, \Sigma_\lambda) \,
\mathrm{d}\lambda \quad ,
$$

where $\Sigma_\lambda$ is the covariance matrix for that value of $\lambda$, and
$p(\lambda)$ says how much weight each Gaussian gets in the average.
This is called a *scale mixture* of Gaussians, and we will call the individual Gaussians its
members.
A mixture of narrow and wide members can have a sharp peak or long tails that no single
Gaussian has.

Mixtures help because each member is Gaussian, so the evidence for each member has a closed
form.
That leaves only an average over $\lambda$, and we can do it in one of two ways:

- *Integrate* over $\lambda$ numerically, inside each likelihood evaluation.
  `ThieleInnesRV` and `ThieleInnesGaiaAstrometry` do this.
- *Sample* $\lambda$ along with the period, eccentricity, and phase, and let the sampler do
  the averaging.
  `AugmentedThieleInnesGaiaAstrometry` does this.

## 2. Radial velocities: `ThieleInnesRV`

### Making the amplitudes linear

The RV of a star with one companion is usually written as

$$
v(t) = K \left[ \cos(\omega + f) + e \cos\omega \right] + v_0 \quad .
$$

Expanding the cosine of the sum and collecting terms gives

$$
v(t) = (K \cos\omega) \, (\cos f + e) - (K \sin\omega) \, \sin f + v_0 \quad .
$$

This is the same curve, but now everything that depends on $K$ and $\omega$ is in two
numbers that multiply known functions of time.
So the model is linear in

$$
\beta = (K\cos\omega, \, K\sin\omega) \quad ,
$$

which are `rv_kcosw` and `rv_ksinw` in `harv`, and we no longer need to sample $\omega$.
It helps to picture $\beta$ as a point in a plane: its distance from the origin,
$r = \sqrt{\beta_1^2 + \beta_2^2}$, is the semi-amplitude $|K|$, and its direction is
$\omega$.

### What the physical prior looks like in this plane

`StandardRV` has a Gaussian prior on $K$ with width $\sigma_K$, and a uniform prior on
$\omega$.
To write this as a density in the plane, note that all of the points with a semi-amplitude
between $r$ and $r + \mathrm{d}r$ lie in a ring with area $2\pi r \, \mathrm{d}r$.
The prior probability of that range of $|K|$ is $2 \, \mathcal{N}(r \mid 0, \sigma_K^2) \,
\mathrm{d}r$, where the factor of 2 is there because both signs of $K$ land in the same
ring.
Dividing the probability by the area gives

$$
p(\beta) = \frac{\mathcal{N}(r \mid 0, \sigma_K^2)}{\pi r} \quad .
$$

The important part is the $1/r$.
Rings close to the origin are small, but the prior gives them at least as much probability
as larger rings of the same width, so the points pile up near the origin (panel a below).

If we instead put independent Gaussian priors on $K\cos\omega$ and $K\sin\omega$, the points
do not pile up (panel b).
Few points land in the small rings near the origin, so this prior says that small values of
$|K|$ are unlikely, and the prior density goes to zero at $K = 0$ (orange curve in panel c).
That is a bad prior for a survey in which most stars have no detectable companion.

:::{figure} figures/rv-priors.png
:alt: Three panels. The first shows draws from the physical prior concentrated at the origin of the amplitude plane. The second shows draws from a Gaussian prior, which are spread out. The third shows the implied prior densities on the absolute semi-amplitude, where the physical prior is highest at zero and the Gaussian prior is zero there.
:width: 100%

Draws from the two priors in the plane of the RV amplitudes (a, b), and what each prior says
about the semi-amplitude (c).
The gray curves are the members with $\lambda = 0.02$, 0.1, 0.3, and 0.7 (from left to right).
The physical prior is the weighted average of all members.
:::

### The physical prior as an average of Gaussians

The physical prior is a scale mixture.
We can draw from it with this recipe:

1. Draw an angle $x$ uniformly between 0 and $\pi/2$, and set $\lambda = \sin^2 x$.
2. Draw $K\cos\omega$ and $K\sin\omega$ independently from Gaussians with variance
   $\lambda \, \sigma_K^2$.

(The distribution of $\lambda$ that this gives is known as a
$\mathrm{Beta}(1/2, 1/2)$ distribution.
It lies between 0 and 1 and favors values near both ends.)
The members with small $\lambda$ are narrow, and they are what makes the pile-up at the
origin.

:::{dropdown} Why this recipe gives the physical prior
We average the 2-d Gaussian density of step 2 over the uniform angle $x$, which has density
$2/\pi$:

$$
p(\beta) = \frac{2}{\pi} \int_0^{\pi/2} \frac{1}{2\pi \sigma_K^2 \sin^2 x}
\exp\left( -\frac{r^2}{2 \sigma_K^2 \sin^2 x} \right) \mathrm{d}x \quad .
$$

Now change variables to $q = 1/\tan x$.
This is useful because $1/\sin^2 x = 1 + q^2$ and $\mathrm{d}x / \sin^2 x = -\mathrm{d}q$, so
the integral splits into a part that does not depend on $q$ and an ordinary Gaussian
integral:

$$
p(\beta) = \frac{1}{\pi^2 \sigma_K^2} \, e^{-r^2 / 2\sigma_K^2}
\int_0^\infty e^{-r^2 q^2 / 2\sigma_K^2} \, \mathrm{d}q
= \frac{1}{\pi^2 \sigma_K^2} \, e^{-r^2 / 2\sigma_K^2} \,
\sqrt{\frac{\pi}{2}} \, \frac{\sigma_K}{r} \quad .
$$

Collecting the constants gives $\mathcal{N}(r \mid 0, \sigma_K^2) / (\pi r)$, the physical
prior from above.
:::

### The correction to the evidence

For the reference prior we use independent Gaussians with variance $\sigma_K^2$ on each
amplitude.
The ratio of the two priors is then simple, because the exponentials cancel:

$$
\frac{p(\beta)}{p_\mathrm{ref}(\beta)}
= \frac{\mathcal{N}(r \mid 0, \sigma_K^2) / (\pi r)}
       {e^{-r^2/2\sigma_K^2} / (2\pi\sigma_K^2)}
= \sqrt{\frac{2}{\pi}} \, \frac{\sigma_K}{r} \quad .
$$

This says that the physical prior prefers small amplitudes over the reference by a factor
proportional to $1/r$.
From Section 1, the correction is the average of this ratio over the reference posterior:

$$
\ln Z = \ln Z_\mathrm{ref} + \ln\left( \sqrt{\frac{2}{\pi}} \, \sigma_K \right)
+ \ln \left\langle \frac{1}{r} \right\rangle \quad .
$$

The angle brackets mean an average over the Gaussian posterior $\mathcal{N}(m, S)$ of the
two amplitudes.
So the only new thing to compute is the average of $1/|K|$ over the amplitudes that the data
allow.
For a clear detection, this is close to $1/|K|$ at the best-fit $K$.

To compute the average, we write $1/r$ as an integral over Gaussians in $r$:

$$
\frac{1}{r} = \sqrt{\frac{2}{\pi}} \int_0^\infty e^{-u^2 r^2 / 2} \, \mathrm{d}u \quad .
$$

This looks like it makes the problem harder, but we can now average over $\beta$ first, and
the average of a Gaussian over a Gaussian has a closed form.
The result is a one-dimensional integral,

$$
\left\langle \frac{1}{r} \right\rangle = \sqrt{\frac{2}{\pi}} \int_0^\infty
\frac{1}{\sqrt{\det(I + u^2 S)}} \,
\exp\left[ -\frac{u^2}{2} \, m^\mathsf{T} (I + u^2 S)^{-1} m \right] \mathrm{d}u \quad ,
$$

where $I$ is the $2 \times 2$ identity matrix.
The variable $u$ is the mixture width in another form: the member with
$1/\lambda = 1 + \sigma_K^2 u^2$ is the reference Gaussian multiplied by
$e^{-u^2 r^2/2}$.
So $u = 0$ is the reference itself, and larger $u$ means a narrower member.

The integrand is a smooth function that starts at 1 and decreases with $u$.
The first factor makes it fall once $1/u$ is smaller than the uncertainties of the
amplitudes, and the exponential makes it fall once $1/u$ is smaller than the measured
amplitude, because a prior that narrow does not reach the amplitude that the data prefer.
`harv` evaluates the integrand on a fixed number of points that are placed using those
scales, and adds them up.

A useful check is the case where the data say nothing about the orbit.
The posterior is then the reference prior ($m = 0$, $S = \sigma_K^2 I$), and the average of
$1/r$ is $\sqrt{\pi/2} / \sigma_K$, so the correction is exactly zero.
It has to be, because the evidence cannot depend on the prior on an orbit that the data do
not constrain.

### Drawing posterior samples

Each value of $u$ on our grid corresponds to one member of the mixture.
Its contribution to the integral combines how much weight that member has in the prior and
how well it explains the data, so it is proportional to the probability of that member given the
data.
To draw $K\cos\omega$ and $K\sin\omega$, `harv` picks one value of $u$ at random, with
probability proportional to its contribution to the integral, and then draws the amplitudes
from the Gaussian posterior for that member.
All other linear parameters (e.g., the systemic velocity) are updated consistently in the
same step.

## 3. Astrometry: two circular motions

### The Thiele-Innes constants

On the sky, the orbit of the photocenter is a projected ellipse.
Let $X = \varrho \cos f$ and $Y = \varrho \sin f$ be the position in the plane of the orbit,
where $\varrho = (1 - e^2) / (1 + e \cos f)$ is the separation in units of the semi-major
axis.
These depend only on $P$, $e$, and the phase.
The offsets on the sky toward North and East are then

$$
\Delta\delta = A X + F Y \quad , \qquad
\Delta\alpha^* = B X + G Y \quad ,
$$

(where $\Delta\alpha^*$ is the offset in right ascension times $\cos\delta$), so the size and
orientation of the orbit enter only through the four Thiele-Innes constants, and they enter
linearly.
*Gaia* only measures the position along its scan direction precisely.
That is a weighted sum of these two offsets, plus terms for the position, proper motion, and
parallax, so the full model is still linear in $A, B, F, G$.
In terms of the usual orbital elements, the constants are

$$
\begin{aligned}
A &= a_0 \, (\cos\omega\cos\Omega - \sin\omega\sin\Omega\cos i) \\
B &= a_0 \, (\cos\omega\sin\Omega + \sin\omega\cos\Omega\cos i) \\
F &= -a_0 \, (\sin\omega\cos\Omega + \cos\omega\sin\Omega\cos i) \\
G &= -a_0 \, (\sin\omega\sin\Omega - \cos\omega\cos\Omega\cos i) \quad .
\end{aligned}
$$

These expressions rotate the orbit by $\omega$ in its own plane, tilt it by $i$, and then
rotate it on the sky by $\Omega$.
Each constant mixes all four orbital elements, so it is hard to see what a prior on
$A, B, F, G$ means physically.

### A better set of coordinates

We can untangle them by treating the sky as the complex plane.
A complex number is a convenient way to store a 2-d vector: we put North on the real axis and
East on the imaginary axis, so that the position on the sky is
$\Delta\delta + \mathrm{i} \, \Delta\alpha^*$, and multiplying by $e^{\mathrm{i}\theta}$ rotates a vector by a
position angle $\theta$, from North toward East.
(We write the imaginary unit as an upright $\mathrm{i} = \sqrt{-1}$, to distinguish it from the
inclination $i$.)

Now define two complex numbers from sums and differences of the Thiele-Innes constants:

$$
z_+ = \frac{(A + G) + \mathrm{i} \, (B - F)}{2} \quad , \qquad
z_- = \frac{(A - G) + \mathrm{i} \, (B + F)}{2} \quad .
$$

If we substitute the expressions for $A, B, F, G$, almost everything simplifies.
For example,

$$
\begin{aligned}
A + G &= a_0 \, (1 + \cos i) \, (\cos\Omega\cos\omega - \sin\Omega\sin\omega)
       = a_0 \, (1 + \cos i) \cos(\Omega + \omega) \\
B - F &= a_0 \, (1 + \cos i) \, (\sin\Omega\cos\omega + \cos\Omega\sin\omega)
       = a_0 \, (1 + \cos i) \sin(\Omega + \omega) \quad ,
\end{aligned}
$$

and similarly for the differences, so that

$$
z_+ = \frac{a_0 \, (1 + \cos i)}{2} \, e^{\mathrm{i}(\Omega + \omega)} \quad , \qquad
z_- = \frac{a_0 \, (1 - \cos i)}{2} \, e^{\mathrm{i}(\Omega - \omega)} \quad .
$$

The lengths of $z_+$ and $z_-$ now depend only on the size and inclination of the orbit, and
their directions depend only on $\Omega$ and $\omega$ (panel a below).

They also have a geometric meaning.
The position on the sky at true anomaly $f$ is

$$
\Delta\delta + \mathrm{i} \, \Delta\alpha^* =
\varrho \left( z_+ \, e^{+\mathrm{i}f} + z_- \, e^{-\mathrm{i}f} \right) \quad .
$$

(To get this, write $\cos f = (e^{+\mathrm{i}f} + e^{-\mathrm{i}f})/2$ and
$\sin f = (e^{+\mathrm{i}f} - e^{-\mathrm{i}f})/2\mathrm{i}$ in $X$ and $Y$, and collect the
terms that multiply each exponential.)
As the body moves around its orbit, $z_+$ turns in one direction (North toward East) and
$z_-$ turns in the other, and the orbit is their sum (panel b).
For a circular orbit, for which $\varrho = 1$, these are two uniform circular motions.
When only one is present, the orbit is a circle, i.e., it is face-on.
When both have the same length, the motions along one axis cancel and the orbit collapses to
a line, i.e., it is edge-on.
In between, the balance of the two lengths sets the inclination (panel c).
If $z_+$ is longer, $\cos i$ is positive and the orbit runs from North toward East, and if $z_-$
is longer, it runs the other way.

:::{figure} figures/z-plus-minus.png
:alt: Panel a shows z-plus and z-minus as two arrows on the sky with their lengths and angles. Panel b shows the two arrows rotating in opposite directions, with their sum tracing an ellipse. Panel c shows circular orbits at five inclinations with bars for the lengths of z-plus and z-minus, which sum to the semi-major axis.
:width: 100%

The coordinates $z_+$ and $z_-$, drawn for a circular orbit with $\cos i = 0.5$,
$\omega = 30^\circ$, and $\Omega = 50^\circ$ in (a) and (b).
North is up and East is to the left.
:::

:::{dropdown} Are these epicycles?
In the original, geometric sense, yes.
Panel (b) is a small circle (an epicycle) whose center moves along a larger one (the deferent).
What is special here is that the two motions have the same rate and opposite directions, which
for a circular orbit always gives an ellipse centered on the center of mass.
An edge-on orbit, for which two circles of the same size combine into a straight line, is known
in the history of astronomy as a *Tusi couple*.

They are not the epicycles of galactic or planetary dynamics.
Those describe an orbit that is slightly eccentric, as a small ellipse around a point that moves
on a circle, and they are an approximation for small eccentricity.
Here, $z_-$ comes from viewing the orbit at an angle, and the expression above is exact.

The math is closely related, though, because any ellipse that is traced at a steady rate is a
sum of two opposite circular motions.
For a Kepler orbit with a small eccentricity, the displacement from the point moving on the
circle, in units of the semi-major axis and in a frame that rotates with that point, is

$$
-e \cos M + 2 \mathrm{i} \, e \sin M
= \frac{e}{2} \, e^{+\mathrm{i}M} - \frac{3e}{2} \, e^{-\mathrm{i}M} \quad ,
$$

where $M$ is the mean anomaly, and the real and imaginary parts are the radial and tangential
directions.
(The $e$ in the exponentials is the usual constant, and the others are the eccentricity.)
The lengths of the two terms add up to $2e$ and differ by $e$, which are the long and short
semi-axes of the familiar 2:1 epicycle.
The term that turns against the orbit is the longer one, so the epicycle is traced backward.
:::

To go back to the usual elements, we use the lengths for the size and inclination,

$$
a_0 = |z_+| + |z_-| \quad , \qquad
\cos i = \frac{|z_+| - |z_-|}{|z_+| + |z_-|} \quad ,
$$

and the position angles of the two vectors for the orientation:

$$
\Omega + \omega = \arg z_+ \quad , \qquad \Omega - \omega = \arg z_- \quad .
$$

There are two solutions for the angles.
Adding $180^\circ$ to both $\omega$ and $\Omega$ changes their sum by a full turn and leaves their
difference as it was, so both solutions describe the same motion on the sky.
This is the well-known mirror ambiguity of astrometric orbits, which RVs can break.

## 4. The physical prior on $z_+$ and $z_-$

### What we want

The physical prior, which is the same one that `StandardGaiaAstrometry` uses, says that:

- orbits are randomly oriented in space, so $\omega$ and $\Omega$ are uniform and $\cos i$ is
  uniform between $-1$ and $1$;
- $a_0$ has a half-Gaussian prior (a Gaussian restricted to positive values) with width
  $\sigma_a$, which is highest at $a_0 = 0$.
  `harv` scales $\sigma_a$ with the period as $P^{2/3}$, following Kepler's third law, and
  with the parallax.

In terms of $z_\pm$, this makes the two directions uniform and independent, so what is left is
the prior on the two lengths.
Panel (a) of the figure at the end of this section shows how these work: the size of an
orbit is the sum of the lengths, and the inclination is how the sum is divided.
Since $\cos i$ is uniform, every way of dividing $a_0$ between the two is equally likely.

### The recipe

This prior is also a scale mixture, now with two variables, $U$ and $V$:

1. Draw $U$ uniformly between 0 and 1.
2. Draw an angle $x$ uniformly between 0 and $\pi/2$, and set $V = \sin^2 x$, as for
   $\lambda$ in the RV case.
3. Draw the North and East components of $z_+$ from Gaussians with variance
   $\sigma_a^2 \, U^2 \, V$, and those of $z_-$ from Gaussians with variance
   $\sigma_a^2 \, U^2 \, (1 - V)$.

Written as equations, step 3 is

$$
z_+ \sim \mathcal{N}\left(0, \; \sigma_a^2 U^2 V \right) \quad , \qquad
z_- \sim \mathcal{N}\left(0, \; \sigma_a^2 U^2 (1 - V) \right)
\qquad \text{(for each component)} \quad .
$$

The two variables have different jobs.
$U$ makes both vectors typically longer or shorter together, so it sets the typical size of the orbit.
$V$ sets which of the two vectors is typically longer, so it favors one sense of rotation or
the other, and with it a range of inclinations.
Panels (b) and (c) of the figure at the end of this section show this.
Neither is a property of the orbit: they set the widths from which $z_\pm$ are drawn, so
many different orbits are possible for the same $U$ and $V$.

### Why it works

We can average over the two variables one at a time.

*First, average over $V$ at a fixed $U$.*
The result is that $\cos i$ becomes exactly uniform, and that $a_0$ follows

$$
p(a_0 \mid U) = \sqrt{\frac{2}{\pi}} \, \frac{a_0^2}{(\sigma_a U)^3} \,
\exp\left( -\frac{a_0^2}{2 \, \sigma_a^2 U^2} \right) \quad .
$$

This is the Maxwell distribution, which is familiar as the distribution of speeds in a gas
whose three velocity components are Gaussian.
It appears here for the same reason.
Imagine an arrow in 3-d space that is perpendicular to the plane of the orbit and has length
$a_0$.
A randomly oriented orbit is one whose arrow has no preferred direction, and the simplest
such distribution is a round 3-d Gaussian cloud, in which each component of the arrow has
width $\sigma_a U$.
The length of the arrow then follows a Maxwell distribution, and its inclination is random.

*Then, average over $U$.*
A single Maxwell distribution is zero at $a_0 = 0$, which is not what we want.
But averaging over clouds of all widths between 0 and $\sigma_a$ fills in the small orbits,
and the result is exactly the half-Gaussian prior on $a_0$.
(A way to see this is that if an arrow is drawn from a round Gaussian cloud, its component along
any one axis is Gaussian.
That component is the length of the arrow times the cosine of a random angle, and for random
directions the size of this cosine is uniform between 0 and 1.
So a Maxwell-distributed length times a uniform number, which is what $U$ does, is a
half-Gaussian.)
As an equation:

$$
\int_0^1 p(a_0 \mid U) \, \mathrm{d}U
= \sqrt{\frac{2}{\pi}} \, \frac{1}{\sigma_a} \,
\exp\left( -\frac{a_0^2}{2 \sigma_a^2} \right) \quad .
$$

:::{dropdown} The algebra for both averages
**What we are aiming for.**
Let $r_+ = |z_+|$ and $r_- = |z_-|$, so $a_0 = r_+ + r_-$.
If $\cos i$ is uniform, then at a given $a_0$ the length $r_+$ is equally likely to be
anywhere between 0 and $a_0$, so its density is $1/a_0$.
A prior with random inclinations therefore has the form
$p(r_+, r_-) = p(a_0) / a_0$, i.e., it depends on the lengths only through their sum.

**Average over $V$.**
Write $s = \sigma_a U$ and $V = \sin^2 x$.
The length of a 2-d vector whose components are Gaussian with variance $s^2 V$ has density
$r/(s^2 V) \, e^{-r^2 / (2 s^2 V)}$, so for the two lengths together

$$
p(r_+, r_- \mid U, x) = \frac{r_+ r_-}{s^4 \sin^2 x \cos^2 x}
\exp\left[ -\frac{1}{2 s^2}
\left( \frac{r_+^2}{\sin^2 x} + \frac{r_-^2}{\cos^2 x} \right) \right] \quad .
$$

The key step is to complete a square in the exponent, using
$1/\sin^2 x = 1 + 1/\tan^2 x$ and $1/\cos^2 x = 1 + \tan^2 x$:

$$
\frac{r_+^2}{\sin^2 x} + \frac{r_-^2}{\cos^2 x} = (r_+ + r_-)^2 + h^2 \quad , \qquad
h = \frac{r_+}{\tan x} - r_- \tan x \quad .
$$

The first term is just $a_0^2$ and does not depend on $x$.
So the average over $x$ only involves $h$, which runs from $+\infty$ to $-\infty$ as $x$ goes
from 0 to $\pi/2$.

We also have $1/(\sin^2 x \cos^2 x) = 1/\sin^2 x + 1/\cos^2 x$, so there are two integrals to
do:

$$
J_+ = \int_0^{\pi/2} \frac{e^{-h^2/2s^2}}{\sin^2 x} \, \mathrm{d}x \quad , \qquad
J_- = \int_0^{\pi/2} \frac{e^{-h^2/2s^2}}{\cos^2 x} \, \mathrm{d}x \quad .
$$

Since $\mathrm{d}h = -(r_+ / \sin^2 x + r_- / \cos^2 x) \, \mathrm{d}x$, one combination of
them is an ordinary Gaussian integral:

$$
r_+ J_+ + r_- J_- = \int_{-\infty}^{\infty} e^{-h^2/2s^2} \, \mathrm{d}h
= \sqrt{2\pi} \, s \quad .
$$

The two terms on the left are equal.
To see this, change variables in $J_-$ to the angle $x'$ defined by
$r_- \tan x = r_+ / \tan x'$.
This swaps the two terms in $h$, which only changes its sign, and it turns
$r_- \, \mathrm{d}x / \cos^2 x$ into $r_+ \, \mathrm{d}x' / \sin^2 x'$.
So each term is half of the total, and

$$
J_+ + J_- = \sqrt{\frac{\pi}{2}} \, s \left( \frac{1}{r_+} + \frac{1}{r_-} \right)
= \sqrt{\frac{\pi}{2}} \, s \, \frac{a_0}{r_+ r_-} \quad .
$$

Putting this back, with the density $2/\pi$ of the uniform angle $x$,

$$
p(r_+, r_- \mid U) = \frac{2}{\pi} \, \frac{r_+ r_-}{s^4} \, e^{-a_0^2 / 2s^2} \,
\sqrt{\frac{\pi}{2}} \, s \, \frac{a_0}{r_+ r_-}
= \frac{1}{a_0} \left[ \sqrt{\frac{2}{\pi}} \, \frac{a_0^2}{s^3} \,
e^{-a_0^2 / 2s^2} \right] \quad .
$$

This has the form $p(a_0) / a_0$ that we wanted, so the inclinations are random, and the
part in brackets is the Maxwell distribution.

**Average over $U$.**
Substitute $t = 1/U^2$, for which $\mathrm{d}U / U^3 = -\mathrm{d}t / 2$.
The integral over $U$ becomes a simple exponential integral:

$$
\sqrt{\frac{2}{\pi}} \, \frac{a_0^2}{\sigma_a^3}
\int_0^1 \frac{e^{-a_0^2 / (2 \sigma_a^2 U^2)}}{U^3} \, \mathrm{d}U
= \sqrt{\frac{2}{\pi}} \, \frac{a_0^2}{2 \sigma_a^3}
\int_1^\infty e^{-a_0^2 t / 2 \sigma_a^2} \, \mathrm{d}t
= \sqrt{\frac{2}{\pi}} \, \frac{1}{\sigma_a} \, e^{-a_0^2 / 2\sigma_a^2} \quad ,
$$

which is the half-Gaussian prior on $a_0$.
:::

:::{figure} figures/u-v-mixture.png
:alt: Panel a shows the plane of the lengths of z-plus and z-minus with lines of constant semi-major axis and rays of constant inclination. Panel b shows prior densities on the semi-major axis for several values of U, the physical prior, which is highest at zero, and the Gaussian prior, which is zero there. Panel c shows prior densities on the cosine of the inclination for several values of V, the uniform physical prior, and the Gaussian prior, which peaks at edge-on.
:width: 100%

How the lengths of $z_\pm$ map to size and inclination (a), and what $U$ and $V$ do to the prior
on each (b, c).
Panel (b) shows members with $U = 0.25$, 0.5, 0.75, and 1 (from left to right), averaged over
$V$.
Panel (c) shows members with $V = 0.05$, 0.2, 0.8, and 0.95 (from left to right), which
look the same for any $U$.
The physical prior (blue) is the weighted average over all members.
Gaussian priors on $A, B, F, G$ (orange) favor large and edge-on orbits.
:::

### What goes wrong with Gaussian priors on $A, B, F, G$

Independent Gaussian priors with width $\sigma_a$ on the four Thiele-Innes constants
correspond to a single member of the mixture, with $U = 1$ and $V = 1/2$.
That prior is different from the physical prior in three ways:

- It says that small orbits are very unlikely. For small $a_0$, the prior density on $a_0$
  is proportional to $a_0^3$, because all four constants have to be small at once.
- It favors edge-on orbits, and gives zero probability density to exactly face-on orbits.
- It favors short periods when there is no clear detection.
  The data then still tell us that each amplitude is small, and a wide prior spreads its
  probability over many large values that the data rule out.
  So for each amplitude, the evidence goes down as one over the width of its prior.
  The width scales with period as $P^{2/3}$, so with one amplitude ($a_0$) the evidence
  falls as $P^{-2/3}$, but with four independent amplitudes it falls as
  $(P^{-2/3})^4 = P^{-8/3}$.

In our benchmarks with simulated *Gaia*-like data and with HD 4747, using this prior lowered
the logarithm of the total evidence (i.e., $Z$ averaged over period, eccentricity, and phase
as well) by 0.7 to 6.7, and noticeably shifted the posteriors for weak signals and partial
orbits.
It is still available as `ThieleInnesGaiaAstrometry(orientation_prior="gaussian")`, because
it is fast and fine for a quick look at data with a clear signal.

## 5. Integrating over $U$ and $V$: `ThieleInnesGaiaAstrometry`

### The evidence for one member

As for RVs, we marginalize with a Gaussian reference prior and then correct the evidence.
We first work out the evidence for one member of the mixture, i.e., for fixed $U$ and $V$, and
then average over members.

The reference is a Gaussian with variance $2\sigma_a^2$ on each of $A, B, F, G$, which is the
same as a Gaussian with variance $\sigma_a^2$ on each component of $z_+$ and $z_-$.
(This is not the Gaussian prior criticized in the previous section, which is narrower by
$\sqrt{2}$.
Here it is only a tool, and it does not affect the final answer.)
The reference is at least as wide as every member of the mixture, since $U^2 V$ and $U^2 (1 - V)$ are
never larger than 1.
That matters because the correction reweights the reference: we can always make a Gaussian
narrower by down-weighting its tails, but making it wider would mean up-weighting its tails by
factors that grow without limit.

It is easiest to see what the correction looks like with a single amplitude $z$, in units of
$\sigma_a$.
The reference prior then has variance 1, and the reference posterior has some mean $m$ and
variance $S$.
Changing to a narrower prior with variance $d$ changes the evidence by the factor

$$
\frac{Z(d)}{Z_\mathrm{ref}} = \frac{1}{\sqrt{M}} \,
\exp\left[ -\frac{(1 - d) \, m^2}{2 M} \right] \quad , \qquad
M = d + (1 - d) \, S \quad .
$$

The two parts have opposite effects.
The first part rewards a narrow prior, because it does not waste probability on large
amplitudes.
It is larger than 1 whenever the data are informative ($S < 1$).
The exponential penalizes a prior that is too narrow to reach the measured amplitude $m$.
The best prior width is a compromise between the two, and for a well-measured amplitude it is
close to $|m|$.

:::{dropdown} Where this factor comes from
From Section 1, the factor is the ratio of the two priors averaged over the reference
posterior.
The ratio of the priors is

$$
\frac{\mathcal{N}(z \mid 0, d)}{\mathcal{N}(z \mid 0, 1)}
= \frac{1}{\sqrt{d}} \, e^{-q z^2 / 2} \quad , \qquad q = \frac{1}{d} - 1 \quad ,
$$

and $q$ is never negative because $d \le 1$.
The average of $e^{-qz^2/2}$ over a Gaussian with mean $m$ and variance $S$ is a standard
integral (complete the square in the exponent):

$$
\left\langle e^{-q z^2 / 2} \right\rangle = \frac{1}{\sqrt{1 + q S}} \,
\exp\left[ -\frac{q \, m^2}{2 \, (1 + q S)} \right] \quad .
$$

Multiplying by $1/\sqrt{d}$ and using $d \, (1 + q S) = d + (1 - d) \, S = M$ gives the
result above.
:::

The real problem has four amplitudes, the two components each of $z_+$ and $z_-$, whose
uncertainties can be correlated.
The formula has the same form, with matrices in place of numbers:

$$
\frac{Z(U, V)}{Z_\mathrm{ref}} = \frac{1}{\sqrt{\det M}} \,
\exp\left[ -\frac{1}{2} \, m^\mathsf{T} C M^{-1} C \, m \right] \quad ,
$$

with

$$
M = D + C S C \quad , \qquad C = \sqrt{I - D} \quad .
$$

Here $m$ and $S$ are the mean and covariance matrix of the four amplitudes in the reference
posterior, in units of $\sigma_a$, and $D$ is a diagonal matrix with the prior variances of
the member: $U^2 V$ twice, for $z_+$, and $U^2 (1 - V)$ twice, for $z_-$.
The matrix $C$ plays the role of $\sqrt{1 - d}$ above.

### The average over members

The full correction is the average of this factor over $U$ and $V$, using the angle $x$ in
place of $V = \sin^2 x$:

$$
\ln Z = \ln Z_\mathrm{ref} + \ln \left[ \frac{2}{\pi}
\int_0^1 \mathrm{d}U \int_0^{\pi/2} \mathrm{d}x \,
\frac{Z(U, \sin^2 x)}{Z_\mathrm{ref}} \right] \quad .
$$

This is the key equation behind `ThieleInnesGaiaAstrometry`.
It says to try every member of the mixture, ask how well each one explains the data, and take
the average, weighted by the prior on $U$ and $V$.
Again, if the data say nothing about the orbit ($m = 0$ and $S = I$), then $M = I$, every
factor is 1, and the correction is zero.

There is no closed form for this integral that we know of, so `harv` computes it numerically
for every likelihood evaluation.
The number of points is fixed, about 4400, because JAX compiles code for arrays of fixed
shape.
What is adapted to each evaluation is where the points go.
For a clear detection, only a narrow range of $U$ and $V$ matters, so `harv` first evaluates
the integrand at a few dozen values of $U$ to find where it is large, and then places the points
there.
The matrix algebra is only done once per evaluation: since $D$ has only two distinct values,
the determinant and the exponent can be expanded in powers of $U^2 V$ and $U^2 (1 - V)$ with
coefficients that depend only on $m$ and $S$, and each additional point costs only a few
multiplications.

The result agrees with much slower and independent calculations to better than $10^{-4}$ in
$\ln Z$, including for near face-on orbits, non-detections, and orbits as large as
$15 \, \sigma_a$, and typically to about $10^{-6}$.
But computing 4400 points is not free, and it makes each likelihood evaluation 4 to 30 times
slower than the plain Gaussian marginalization, depending on the CPU.

### Practical consequences

*Posterior samples* are drawn as for RVs: `harv` picks a grid point $(U, V)$ with probability
proportional to its contribution to the integral, and then draws the amplitudes from the
Gaussian posterior for that member.

*The constants must be marginalized.*
The Gaussian prior on $A, B, F, G$ in this parameterization is only the reference.
If the constants were sampled instead of marginalized, there would be no correction, and the
reference would silently become the prior.
`harv` raises an error in that case.

*A positive parallax* can be marginalized at the same time.
Its prior is then a Gaussian cut off at zero, so for each member we also multiply by the
fraction of the parallax posterior that is positive, relative to the same fraction for the
reference.

## 6. Sampling $U$ and $V$: `AugmentedThieleInnesGaiaAstrometry`

Instead of computing the average over $U$ and $V$ inside every likelihood evaluation, we can
let the sampler do it.
We add them to the list of sampled parameters (`ti_u_mixture` and `ti_v_mixture`), with the
priors from the recipe in Section 4.
For $V$, `ti_v_mixture` is the uniform variable behind it: $v = 2 x / \pi$, so that
$V = \sin^2(\pi v / 2)$ and $v$ is uniform between 0 and 1.
At given values of $U$ and $V$, the prior on the amplitudes is an ordinary Gaussian, so the
analytic marginalization applies directly, with no correction and no numerical integral.
This is a common trick in statistics known as *data augmentation*, which is where the name
comes from: we add variables that we do not care about because they make the rest of the
problem easy.

In this parameterization, the linear parameters are the components of $z_+$ and $z_-$
themselves (`ti_z_plus_real`, `ti_z_plus_imag`, `ti_z_minus_real`, `ti_z_minus_imag`, where
real is North and imaginary is East).
This is because their priors are independent at fixed $U$ and $V$, whereas those on
$A, B, F, G$ are not (unless $V = 1/2$).
Inverting the definitions gives the Thiele-Innes constants,

$$
\begin{aligned}
A &= \mathrm{Re}\,z_+ + \mathrm{Re}\,z_- \quad , &\qquad
B &= \mathrm{Im}\,z_+ + \mathrm{Im}\,z_- \quad , \\
G &= \mathrm{Re}\,z_+ - \mathrm{Re}\,z_- \quad , &\qquad
F &= \mathrm{Im}\,z_- - \mathrm{Im}\,z_+ \quad ,
\end{aligned}
$$

which are only sums and differences, so the model is still linear.

Averaging over the sampled values of $U$ and $V$ is the same integral as in Section 5, so both
parameterizations have the same prior, evidence, and posterior on the orbit.
$U$ and $V$ carry no information about the orbit beyond what is in $z_\pm$, so `harv` drops
them when converting samples to the usual orbital elements.

## 7. Summary: three parameterizations, one prior

`harv` has three parameterizations for astrometric orbits with the same physical prior.
They differ in how the size and orientation are handled:

| Parameterization | Sampled parameters | Linear orbit parameters | How the orientation is handled |
|---|---|---|---|
| `StandardGaiaAstrometry` | $P, e$, phase, $\omega, \Omega, \cos i$ | $a_0$ | the angles are sampled |
| `AugmentedThieleInnesGaiaAstrometry` | $P, e$, phase, $U, V$ | components of $z_+, z_-$ | the angles are marginalized, and $U, V$ are sampled |
| `ThieleInnesGaiaAstrometry` | $P, e$, phase | $A, B, F, G$ | the angles are marginalized, and $U, V$ are integrated numerically |

For RVs, `StandardRV` samples $\omega$, and `ThieleInnesRV` integrates numerically over the
single mixture variable.

Going down the table, there are fewer parameters to sample.
This helps rejection sampling the most, because the chance that a random prior sample matches
the data drops quickly with every extra parameter.
The cost of one likelihood evaluation is similar for the first two and much higher for the
last.
Which one is fastest therefore depends on the sampler and the data.
See {doc}`../at-scale` for measured run times and recommendations.

## 8. Related work

The coordinates $z_+$ and $z_-$ are not new.
The position angles of these two vectors are what the standard recipe for converting
Thiele-Innes constants to orbital elements computes, $\tan(\Omega + \omega) = (B - F) / (A + G)$
and $\tan(\Omega - \omega) = (B + F) / (A - G)$ (see, e.g.,
[Mendez et al. 2017](https://arxiv.org/abs/1709.06582) and
[Claveria et al. 2019](https://arxiv.org/abs/1905.05832)).
The design notes of the [virgil](https://github.com/benjaminpope/virgil/pull/195) package
define the same pair of complex numbers, up to a factor of 2 and a reflection, and also use
their lengths to get $a_0$ and $\cos i$.

There is a close analogy in searches for continuous gravitational waves from rotating neutron
stars.
That signal is also linear in four amplitudes that mix the strength and orientation of the
source, and the natural prior is also that sources are randomly oriented.
[Whelan et al. (2014)](https://arxiv.org/abs/1311.0065) introduced coordinates that split the
four amplitudes into left- and right-circularly polarized parts, which are the counterparts of
$z_-$ and $z_+$.
(The lengths depend on inclination as $[(1 \pm \cos i)/2]^2$ instead of $(1 \pm \cos i)/2$, so the
prior in this note does not carry over directly.)
In the same context, [Prix (2024)](https://arxiv.org/abs/2409.13069) uses a half-Gaussian prior
on the overall amplitude, as we do for $a_0$.

That Gaussian priors on the Thiele-Innes constants imply an unphysical prior on the orbit is
also known.
The virgil notes derive the prior on $\cos i$ that we show in Section 4 for the Gaussian case,
and propose to correct for it by reweighting samples.
The authors of [kima](https://arxiv.org/abs/2606.24132) advise against using the Thiele-Innes
parameters with their default Gaussian priors for comparing models.

We are not aware of previous work that writes the physical prior as an average of Gaussians over
$U$ and $V$, though scale mixtures and data augmentation are both standard tools in statistics.
The virgil notes point out that no mixture of Gaussians that share a *single* width for all four
constants gives random orientations.
The representation here avoids this because $z_+$ and $z_-$ have different widths, set by $V$.
