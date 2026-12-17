# Numerical implementation of e-PS and its benchmarks

The experiments in [Sections 6–7 and Appendix D](draft/main.pdf) use e-value-based posterior sampling (e-PS) to choose which hypothesis to sample and e-BH to control the false discovery rate (FDR). This guide describes the current code. The saved results at revision `9ee2dcc` predate the warm-up change.

**One pull is one observation from one arm.** A five-dimensional vector counts as one pull. Each budget is the total across arms, including initialization. Watermark calibration tokens are excluded from the evaluation budget.

| Experiment | Arms | Nonnulls | Target FDR | Initialization per arm | Horizon | Trials |
|---|---:|---:|---:|---|---:|---:|
| [Gaussian and Student-t](#simulation-design) | 50 | 5 | 0.05 | 1 Oracle or 5 Adaptive | 15,000 | 200 per setting |
| [Gaussian betting](#gaussian-betting) | 50 | 5 | 0.05 | 1 | 15,000 | 200 |
| [Sensitivity](#sensitivity-to-exploration-variance) | 50 | 5 | 0.05 | As in main simulations | 15,000 | 200 per setting and coefficient |
| [Galaxy Zoo](#galaxy-zoo) | 10,000 | 1,096 | 0.05 | 5 votes | 5,000,000 | 200 |
| [Jester](#jester) | 140 | 22 | 0.10 | 1 rating | 2,000,000 | 200 |
| [Watermark, full defaults](#watermark-detection) | 500 | Varies | 0.10 | 1 read | 40,000 | 5 pools × 40 |
| [Watermark, saved pilot](#watermark-detection) | 16 | Varies | 0.10 | 1 read | 1,500 | 2 pools × 100 |

**Warm-up and archived results.** New runs collect all $r_0$ observations per arm before testing. The first full e-BH check uses the observation at pull $r_0K$. Before then, evidence accumulates and the rejection set stays empty. New simulation, Jester and watermark configurations record this time in `first_ebh_pull`. The archived versions tested during warm-up and froze early rejections. This can change first-hit times and, for Adaptive, later allocations and estimates. Galaxy Zoo already tested at the end of warm-up. Use the saved source snapshots for exact historical replay and fresh output directories for new runs.

**Which results are available?** The repository contains the 200-trial simulations, Galaxy Zoo and Jester runs, and the small watermark pilot. Some draft figures use older runs. See [the figure-by-figure comparison](#differences-from-the-draft) before attributing a plotted result to the settings above. The [reproduction instructions](#reproduction-and-checks) include software versions, commands and numerical checks.

[Allocation scores](#allocation-scores) · [e-BH](#e-bh-and-freezing) · [Oracle and Adaptive](#oracle-and-adaptive-evidence) · [Student-t quadrature](#noncentral-student-t-likelihood-and-quadrature) · [Fixed-budget BH](#fixed-budget-bh-in-the-simulations) · [Stopping times and figures](#simulation-summaries-and-figures)

## One round of sampling and testing

Keep the original family size $K$ fixed. For each arm store its local count $n$, log evidence $L=\log E$ and cumulative variance proxy $V$. Start with $n=L=V=0$, so $E=1$, and an empty rejection set. Use natural logarithms unless a base is shown. The [simulation loop](bandit/simulation.py) uses 64-bit floating-point arithmetic for evidence and 64-bit integer counts.

1. **Select** among unrejected arms with observations available. During initialization follow the experiment's specified order. Subsequently use the scores below. All inputs to the choice are known **before** the new observation.
2. **Set the bet** for the selected arm's local observation $i=n+1$ from its past data or the deterministic schedule. Fix the associated variance contribution before observing the outcome.
3. **Observe and update** that arm only. Add the log e-increment to $L$, add the variance contribution to $V$, increment $n$ and update the estimates for the next bet. Every unselected arm has multiplicative increment one.
4. **Apply e-BH** to all $K$ log e-values on the last warm-up pull and after each subsequent pull. Freeze newly rejected arms permanently. Keep their evidence in subsequent tests. Record the resulting set at any checkpoint or first crossing. If no arm remains eligible, carry the state forward without further pulls.

Galaxy Zoo fixes a whole allocation before observing a phase and applies e-BH at its end. The [ordinary BH baseline](#fixed-budget-bh-in-the-simulations) uses a different sampling and testing loop.

### Allocation scores

For an initialized arm, define $W=\max(V,c)$ and the variance of its randomized **mean** score

$$
G(n,V)=\frac{a W}{n^2}
\left[\log\!\left(\frac{8K\zeta(s)}{\delta}\right)
+s\log\!\left(1+\log_2(W/c)\right)\right].
$$

The defaults are $s=2$, $a=0.1$, $\delta=0.1$ and $c=1$, with $c=0.25$ for Galaxy Zoo. Here $8K\zeta(2)=4K\pi^2/3$. The factor 8 corresponds to a one-sided allocation of $\delta/(8K)$ per arm. The floor is applied **once to the cumulative sum**. At $V\le c$ the second log term is zero. In the draft's notation $G=v_{k,t-1}/n$ for the choice at global time $t$. Dividing $G$ by $n$ again would change the policy.

| Policy | Rule after initialization |
|---|---|
| e-PS | Draw independent standard normals $Z_k$ and maximize $L_k/n_k+\sqrt{G_k}Z_k$. |
| UCB | Maximize $L_k/n_k+\sqrt{2G_k}$ with no additional log-count factor. |
| Greedy | Maximize **total** $L_k$, breaking exact ties uniformly. |
| Uniform | Choose an eligible arm uniformly at random. |

The first maximum in arm order wins exact score ties for e-PS and the upper confidence bound (UCB) rule. UCB is included in the main simulations and Gaussian betting. The three applications compare e-PS, Greedy and Uniform.

The [command-line coefficient](main.py) `--variance-a` is the effective $a$. Internally, `STITCHED_A` is $A=(2^{1/4}+2^{-1/4})^2/2\approx2.06066017$. The runner passes `variance_multiplier` $=a/A\approx0.04852814$ and the score routine multiplies by $A$. The code sets $\kappa=0$ and omits the additional $n r_{k,n}^2$ floor for estimation error in Theorem 5.1. These are empirical tuning choices. The testing level $\alpha$ and exploration parameter $\delta$ have distinct roles.

### e-BH and freezing

Order the evidence as $L_{(1)}\ge\cdots\ge L_{(K)}$ and compute

$$
r^*=\max\left(\{0\}\cup
\left\{j:L_{(j)}\ge \log\!\frac{K}{\alpha j},\ 1\le j\le K\right\}\right).
$$

If $r^*=0$ reject none. Otherwise reject **all** arms with $L_k\ge\log(K/(\alpha r^*))$. Use the largest passing rank even if an earlier rank failed. For $K=50$ and $\alpha=0.05$, two e-values of 600 with all others equal to one both pass at rank 2 (cutoff 500), although neither reaches the rank-1 cutoff of 1,000.

At the first test, check all arms even if the final observation lowered its arm’s evidence. For subsequent single-pull updates, sorting can be skipped unless the sampled arm's increment is positive and its new $L$ reaches $\log(1/\alpha)$. The previous rejections are frozen and no new rejection can arise otherwise. The [tests](tests/test_simulation.py) compare this shortcut with full step-up decisions. No exponentiation of accumulated log evidence is required.

For the usual anytime FDR argument, each null multiplicative increment must have conditional expectation at most one given the information available just before the observation, including arm selection. This is why the order of selection, betting and observation matters.

## Simulation design

The [runner](bandit/experiment.py) crosses two families with $d\in\{1,5\}$. In each case the scalar parameter shifts every coordinate. Draw $Z\sim N_d(0,I_d)$ independently on each pull. With $\mathbf 1_d$ the vector of ones, generate

$$
X=\theta_k\mathbf 1_d+Z \quad\text{(Gaussian)},\qquad
X=\frac{\theta_k\mathbf 1_d+Z}{\sqrt{U/5}},\quad U\sim\chi^2_5
\quad\text{(Student-t)}.
$$

The Student-t draw uses one independent $U$ shared across the entire vector. Here $\theta_k$ is the noncentrality parameter, with $\mathbb E[X_j]=1.1894160774\,\theta_k$ and null marginal variance $5/3$. The joint likelihood accounts for that shared scale.

**Truth.** Use $a_k$ from `np.linspace(0.02, 1, K)`, which gives $0.02k$ at $K=50$ with one-based arm labels. Set $\theta_k=a_k B_k$ using `default_rng(0).binomial(1, 0.1, 50)`. Recreating the generator for every setting gives the **same** five signals throughout.

| Arm $k$ | 6 | 10 | 27 | 28 | 39 |
|---|---:|---:|---:|---:|---:|
| $\theta_k$ | 0.12 | 0.20 | 0.54 | 0.56 | 0.78 |

All other parameters are zero. Trial variation is conditional on this configuration. The optional `--resample-truth` draws a trial-by-arm matrix and `--nonnull-arms` fixes a user-specified one-based set. Neither was used in the saved experiments.

**Random streams.** For family code $f=1$ (Gaussian) or $2$ (Student-t), use `SeedSequence([2026, f, d]).spawn(13)`. Zero-based children 0–3 are Oracle, 4–7 Adaptive, 8 fixed BH, and 9–12 Betting. Within each four-child group the order is e-PS, Greedy, Uniform, UCB. The mapping is fixed even for a subset of methods. Each child initializes one NumPy `default_rng` for the vectorized trials. Allocation draws and outcomes consume the same child stream. Different methods share truth but have separate draws. Changing the trial count changes draw order, so the 200-trial outputs need not equal the first 200 rows of a 500-trial run.

### Oracle and Adaptive evidence

Both constructions test $\theta_k=0$. Define $b_i$ as the coefficient for local pull $i$. The increment is $\ell_i=\log f_{b_i}(X_i)-\log f_0(X_i)$, using the joint density of the observed vector.

- **Oracle** uses the specified alternative $b_i=a_k$ for every pull, including on null arms. It never reads $B_k$. Sample each arm once in order before switching to the policy.
- **Adaptive** targets $\theta_k\ne0$. Use $b_1=0$ and the signed pooled past mean divided by $C$ thereafter. Here $C=1$ for Gaussian and $C=\sqrt{5/2}\,\Gamma(2)/\Gamma(5/2)=1.189416077435181$ for Student-t. For the next pull update

$$
b_{i+1}=b_i+\frac{\sum_{j=1}^{d}X_{i,j}/(dC)-b_i}{i}.
$$

The first Adaptive pull contributes zero to both $L$ and $V$. There is no clipping or positivity constraint. Complete five round-robin passes over all arms. With $K=50$, the Adaptive rejection set is empty at budgets 50, 94 and 178. Test all 50 arms at pull 250 and start policy-based selection at pull 251 if any arms remain. Oracle and Gaussian Betting first test at pull 50.

For exact replay of [the vectorized loop](bandit/simulation.py), process unfinished trial rows in increasing order. The first $r_0K$ selections are deterministic. At pull $t$ choose arm $1+((t-1)\bmod K)$ without drawing policy scores or ranks. After warm-up, draw policy scores or ranks for the live rows as required by the method. e-PS draws a full row of $K$ normals before masking rejected arms. Next draw the selected arms' Gaussian vectors, then the chi-squares for Student-t. This order matters even for draws that are ultimately masked.

### Gaussian likelihood

For $x\in\mathbb R^d$ and coefficient $b$, the [model](bandit/models.py) uses

$$
\ell_b(x)=b\sum_{j=1}^d x_j-\tfrac12 db^2,\qquad
\Delta V=db^2.
$$

The null and fitted-alternative log-increment means are $-db^2/2$ and $db^2/2$. Both variances are $db^2$. Oracle therefore has $V=nd a_k^2$ and Adaptive has $V=d\sum_{i=1}^n b_i^2$.

**Worked check.** With $d=1$ and Adaptive observations 1 then 2, the first bet is zero and the second is 1. After the second observation $L=1.5$, $V=1$, $b_3=1.5$. At the default $K=50$, the state gives $L/n=0.75$, $G=0.21979375$ and score standard deviation $0.46882166$. The UCB formula gives $1.41301395$ at this state, although the arm is still warming up.

### Noncentral Student-t likelihood and quadrature

Let $m=5+d$, $R\sim\chi_m$ and $h_m(z)=\log\mathbb E[\exp(zR)]$. Integrating the common scale out of the joint density gives the [implemented log ratio](bandit/models.py)

$$
z=\frac{b\sum_j x_j}{\sqrt{5+\sum_j x_j^2}},\qquad
\ell_b(x)=-\tfrac12 db^2+h_m(z).
$$

**Stable evaluation.** Put $C_m=2^{m/2-1}\Gamma(m/2)$. The function `log_chi_mgf` sets $h_m(0)=0$ exactly and switches formulas for large signed arguments.

- For $|z|\le20$, use $h_m=\log\Gamma(m)-\log C_m+z^2/4+\log D_{-m}(-z)$, with the parabolic cylinder function from SciPy `pbdv`.
- For $z>20$, initialize $I_0=\sqrt{2\pi}\exp(z^2/2)\Phi(z)$, $I_1=1+zI_0$ and recur with $I_j=zI_{j-1}+(j-1)I_{j-2}$ through $j=m-1$. Compute the logarithms using `log_ndtr` and `logaddexp`, then return $\log I_{m-1}-\log C_m$.
- For $z<-20$, use $h_m=\log\Gamma(m)-(m-1)\log2-\log\Gamma(m/2)+\log U(m/2,1/2,z^2/2)$ with Tricomi's function from `hyperu`. Gamma factors use `gammaln`.

**Variance proxy.** Under the null, $Q=\sum_j X_j/\sqrt{d(5+\sum_j X_j^2)}$ has the distribution of one coordinate of a uniform point on the unit sphere in $\mathbb R^m$. Use Gauss–Jacobi nodes $q_j$ with both shape parameters $(m-3)/2$, normalizing the weights $w_j$ to sum to one. At each node compute

$$
u_j=-db^2/2+h_m(\sqrt d\,bq_j),\qquad
\widetilde w_j=\frac{w_j\exp(u_j)}{\sum_l w_l\exp(u_l)}.
$$

Compute the weighted mean and centered variance of $u_j$ separately under $w$ and $\widetilde w$. For every pull add the larger of these two variances to $V$. The two laws correspond to the null and the fitted coefficient. Truth labels play no role.

The Oracle table uses 128 nodes. The runner compares every moment against 256 nodes and checks $\sum_j w_j\exp(u_j)=1$ at order 128, each with absolute tolerance $10^{-10}$. The saved maximum order differences were $9.99\times10^{-16}$ for [one dimension](results/simulation/student_t_d1/config.json) and $2.04\times10^{-14}$ for [five](results/simulation/student_t_d5/config.json). For nonzero fitted coefficients evaluated together, use $\max(128,\lceil8\sqrt d\max_i|b_i|\rceil)$ nodes. Zero coefficients contribute zero. Cache up to 32 node/weight pairs and fail on nonfinite proxies.

**Interpretation.** This proxy is a numerical exploration choice. For example, at $d=5$, $b=1$, the larger variance is $4.83048848$, while $2\log\mathbb E_0[\exp(u(\ell-\mathbb E_0\ell))]/u^2=4.99481071$ at $u=0.25$. Orders 128, 256 and 512 agree to the displayed precision. Thus the proxy alone fails the sub-Gaussian bound at this example. The likelihood ratio's unit null expectation is a separate property used for testing.

### Gaussian betting

The [additional experiment](results/betting/gaussian_d1/config.json) uses the same univariate Gaussian model, fixed truth, horizon and level. For testing $\theta_k\le0$ against $\theta_k>0$, use one initialization pull per arm and the deterministic schedule

$$
\lambda_i=\sqrt{\frac{2\log(2/\alpha)}{i\log(1+i)}},\qquad
\ell_i=\lambda_i X_i-\lambda_i^2/2,\qquad
V_n=\sum_{i=1}^n\lambda_i^2.
$$

For a unit-variance Gaussian, the expected multiplicative increment is $\exp(\lambda_i\theta_k)\le1$ under the null. The index $i$ counts pulls of the selected arm, starting at 1. Jester below uses the same schedule at a different level with a sign change and rating rescaling.

## Fixed-budget BH in the simulations

The [Benjamini–Hochberg (BH) baseline](bandit/fixed_horizon.py) uses a separate random stream (zero-based child 8). Both Oracle and Adaptive comparisons use the same baseline for a given family and dimension. At global pull $t$, sample arm $1+((t-1)\bmod K)$, even if it was rejected earlier. Project its observation onto $Y=\sum_{j=1}^d X_j/\sqrt d$. Starting with $p_k=1$, update only the sampled arm's one-sided p-value. The running mean and centered sum of squares use Welford's recursion. With $n$ the new count and $u=Y-\bar Y_{n-1}$, set $\bar Y_n=\bar Y_{n-1}+u/n$ and $M_{2,n}=M_{2,n-1}+u(Y-\bar Y_n)$, starting both at zero.

- **Gaussian.** The null projection has known variance one. Use $p=\Phi(-\sqrt n\,\bar Y_n)$ via SciPy `ndtr`.
- **Student-t.** Keep $p=1$ for $n<2$. Otherwise use $p=F_{t_{n-1}}(-\bar Y_n/\sqrt{M_{2,n}/[n(n-1)]})$ via `stdtr`. This one-sample t calibration is approximate for nonnormal observations. The reference degrees of freedom are $n-1$ even though the data generator uses 5.

After **every pull**, order p-values increasingly, take the largest $j$ with $p_{(j)}\le\alpha j/K$, and reject every arm with $p_k\le\alpha j/K$. Reject none if no rank qualifies. The current set can shrink. A running maximum of its size tracks first crossings only. At each checkpoint, save the current p-values, rejection mask and deterministic pull counts. Monitoring BH this way provides **no anytime FDR guarantee**.

## Simulation summaries and figures

[The experiment runner](bandit/experiment.py) rounds a geometric grid from $K$ to the horizon $H$ with NumPy `rint` and removes duplicates. The ten default total-pull budgets are 50, 94, 178, 335, 631, 1,189, 2,241, 4,223, 7,959 and 15,000. They include initialization.

[The summary code](bandit/results.py) computes each trial's true positive proportion $\mathrm{TPP}=\mathrm{TP}/\max(1,K_1)$ and false discovery proportion $\mathrm{FDP}=\mathrm{FP}/\max(1,R)$, where $K_1$ is the number of signals and $R$ is the number rejected. The reported TPR and FDR average these ratios over trials. For $B$ trials, each Monte Carlo standard error is the sample standard deviation across trials (divisor $B-1$) divided by $\sqrt B$.

**Stopping times.** For each target $r=1,\ldots,K$, record the first pull with **at least $r$ total rejections**. With $\mathcal R_t$ the rejection set after pull $t$, define

$$
\tau_r=\inf\{t:|\mathcal R_t|\ge r\},\qquad
T_r=\min(\tau_r,H),\qquad
\widehat{\mathrm{FDR}}_r=\frac1B\sum_{b=1}^B\mathrm{FDP}_b(T_{r,b}).
$$

Use $\inf\varnothing=\infty$. If a jump crosses several ranks, each gets the same time and the FDP of the full rejection set. At a first crossing the number of ranks reached by then gives the actual rejection count, including overshoot. Multiplying it by $1-\mathrm{FDP}$ and rounding recovers the true positive count. For a missed target, raw hit time and FDP stay missing. The capped summaries use $H$ and both final proportions. The [stopping table](results/simulation/gaussian_d1/stopping_summary.csv) also gives reach probability and conditional mean time and FDP, undefined if no trial succeeds. For example, Gaussian $d=1$ Oracle e-PS reached five rejections in 198/200 trials. Its conditional mean was 6,124.35 pulls and its capped mean was 6,213.11.

[The R plots](plot.R) show pointwise mean $\pm1.96$ Monte Carlo standard errors, clipped to $[0,1]$ for proportions and $[0,H]$ for pulls. The budget axis is linear by default. Stopping plots use capped means through one rank beyond the largest attained across the input curves, with a maximum of $K$. The saved e-value plots end at rank 9, the [BH comparisons](plot_comparison.R) at 12 and the betting panels at 7. Main panels compare e-PS, Greedy and Uniform. Separate panels compare e-PS with UCB and Oracle and Adaptive e-PS with BH. The betting figure shows only the first three policies, although UCB and BH are also simulated. Its “FDP” panel shows mean FDP.

### Figure 1

[The introduction script](intro.py) uses fixed-truth Gaussian $d=5$ Oracle trials for Uniform and e-PS. It reconstructs true-discovery increments from the last rank of each simultaneous jump and sums them across trials at each integer pull. For target $q\in\{10,20,\ldots,90,99\}$ percent, it finds the first pull when the cumulative count reaches $\lceil q B K_1/100\rceil$. This inverts the mean TPR curve. Averaging individual hitting times would answer a different question. For example, with five signals, each trial reaches 90% and 99% on the same pull if it reaches them at all. A missing target or zero signals raises an error. The [saved targets](output/pdf/intro/target_budgets.csv) give 1,254 pulls for e-PS and 6,181 for Uniform at 90%. [The plot](plot_intro.R) uses a base-10 logarithmic budget axis on the left and mean checkpoint FDP against $\ln T$ on the right.

### Sensitivity to exploration variance

[The sweep](sensitivity.py) runs both e-PS constructions and BH in all four settings with 200 trials per coefficient, diagnostics off, seed 2026 and truth seed 0. Values $a=0.05,0.1,0.2$ multiply the reference **variance** by $0.5,1,2$ at a given state. Trials match by index, truth and initial random stream within setting and construction. Subsequent actions may diverge. The analysis checks source digests, configurations, trial states and exact equality of truth, budgets and BH arrays across coefficients. [The plots](plot_sensitivity.R) show TPR against thousands of pulls with the same pointwise normal bands. [Paired comparisons](results/sensitivity/analysis/paired_budget_comparison.csv) use $D_b=\mathrm{TPP}_b(a)-\mathrm{TPP}_b(0.1)$ and report $\bar D\pm t_{0.975,199}\,s_D/\sqrt{200}$ separately at each budget.

The archived [sensitivity runner](results/sensitivity/a0.1/source/main.py) and betting snapshot predate a change to the main simulation's trial-count default. Both experiments used 200 trials. All 29 shared arrays per setting in the saved $a=0.1$ and main runs match byte for byte. Because `analyze` checks the current runner's hash, use the archived engine to reanalyze those saved trials or run a fresh sweep with the current code.

## Galaxy Zoo

**Population and truth.** The [catalog reader](galaxyzoo/galaxy_zoo_data.py) uses
the Hart release's raw Task 01 counts. For each galaxy, let $S$ count
features/disk votes and $N$ count all three answers, including smooth and
star/artifact as failures. Drop missing identifiers, all copies of duplicate
`dr7objid` values, invalid counts, zero totals and rows with inconsistent
reported totals. Require $N\ge30$. The [saved catalog summary](results/galaxyzoo/data_summary.json)
reports 235,818 eligible galaxies out of 239,695. Sample 10,000 uniformly
without replacement **once** and keep this set fixed across 200 replications.
The simulator generates fresh independent Bernoulli votes with replacement
at $p=S/N$. The null is $p\le0.8$, so exactly 1,096 selected galaxies are
nonnull. Only the simulator and evaluator use the archive counts.

**Random streams.** With seed $b=20261002$, initialize NumPy's `default_rng`
for selection from `SeedSequence([b, 0])`. For zero-based replication $r$,
generate one unsigned 64-bit word from each of `SeedSequence([b, 1, r])`
and `SeedSequence([b, 2, r])` for outcomes and allocation, respectively.
Each policy resets these streams. Zero-based arm $k$ uses
`default_rng(SeedSequence([outcome_seed, k]))` and records a success when
its next uniform draw is below $p_k$. Thus policies share the same local
vote sequence even when allocation orders differ.

**Evidence.** Given $x$ simulated successes in the previous $n$ local votes,
set $\tau=0.8$ and compute the [smoothed bet](galaxyzoo/bernoulli_eprocess.py)

$$
q=\min\{1-10^{-6},\max\{\tau,(x+1)/(n+2)\}\},\qquad
u=\log(q/\tau),\quad v=\log((1-q)/(1-\tau)).
$$

For vote $Y$, add $Yu+(1-Y)v$ to log wealth and $(u-v)^2/4$ to cumulative
variance. Use differences of logs for $u$ and of `log1p` values for $v$.
For a true success probability $p$, the expected multiplicative increment is
$1+(p-\tau)(q-\tau)/[\tau(1-\tau)]\le1$ under the null.
When $q=\tau$ the log and variance increments vanish. Within each block, prefix sums give
the history strictly before each vote, so the bet can change during a phase
even though allocations cannot.

**Allocation and testing.** Start with five votes per galaxy. Run e-BH at
$\alpha=0.05$ after warm-up and after every phase. Shorten each phase to the
smaller of 2,048 votes and the distance to the next checkpoint. Before revealing
any outcomes, the [allocator](bandit/batched_sampler.py) draws a multinomial
allocation over unrejected galaxies. Uniform gives all active arms equal
probability. Greedy splits probability equally among exact maximizers of
total log wealth. For e-PS, generate 32 independent Gaussian score vectors
using $s=2$, $a=0.1$, $c=0.25$, $\delta=0.1$. Each arm's probability is its
fraction of wins, with exact ties going to the lowest active index. Each active
arm can receive the entire phase, regardless of its original vote count. Stop
early if all arms are rejected.

As a numerical check, the first four bets all have $q=0.8$. On the fifth,
$q\le5/6$, so $V\le\log^2(1.25)/4\approx0.01245$. All arms therefore
enter the first post-warm-up allocation with $W=0.25$ and $G=0.01409007$.
Their observed log evidence can differ.

**Reporting.** The [experiment](galaxyzoo/galaxy_zoo_iid_experiment.py) saves
15 cumulative budgets, in thousands of votes, at 50, 145, 240, 335, 430,
525, 620, 810, 1,000, 1,500, 2,000, 2,500, 3,000, 4,000 and 5,000.
The first corresponds to checkpoint fraction zero because fractions refer to
the 4,950,000 votes after warm-up. The [analysis](galaxyzoo/galaxy_zoo_iid_analysis.py)
averages true discoveries divided by 1,096 and trial-level FDP separately
at each checkpoint. The [plot](galaxyzoo/plot_galaxy_zoo_iid.R) uses mean
actual votes and pointwise bands of $\pm1.96$ Monte Carlo standard errors,
clipped to $[0,1]$.

The [optional BH comparison](galaxyzoo/benchmark_galaxy_zoo_iid_bh.py) replays
the same streams with deterministic round-robin counts. At budget $B$, each
arm gets $\lfloor B/K\rfloor$ votes and the first $B\bmod K$ get one extra.
Apply BH afresh to the exact upper-tail probabilities
$\Pr\{\mathrm{Binomial}(n,0.8)\ge x\}$ via `binom.sf(x-1,n,0.8)`.
Previously rejected arms remain in rotation. The [saved results](results/galaxyzoo/metrics.csv)
cover only the three e-BH policies.

## Jester

**Population and truth.** Read `userId,jokeId,rating` and group by ascending joke ID, preserving row order within each joke. The [saved population](results/jester_bootstrap/population.csv) contains 1,761,439 ratings in $[-10,10]$ for 140 distinct jokes. Test $H_{0k}:\mu_k\ge 0$ against $\mu_k<0$, where $\mu_k$ is the mean of **all** ratings of joke $k$. The 22 negative means define the same alternatives in all 200 trials. Each pull draws one row uniformly with replacement from that joke. Duplicate ratings retain their frequencies. Sampling jokes independently discards dependence across ratings from the same user. Labels enter only the evaluation.

**Evidence and allocation.** Set $\alpha=0.1$. For the $n$th rating $Y_{k,n}$ of joke $k$, starting at $n=1$, use

$$
\lambda_n=\sqrt{\frac{2\log(2/\alpha)}{n\log(1+n)}},\qquad
\Delta L_{k,n}=-\lambda_n Y_{k,n}/10 - \lambda_n^2/2,\qquad
V_{k,n}=\sum_{j=1}^n\lambda_j^2.
$$

The minus sign rewards negative ratings. The division by 10 places the observation in $[-1,1]$, so the Hoeffding penalty is $\lambda_n^2/2$. Precompute the schedule, $V$ and the stitched variance numerator with $c=1$ through the horizon. Pull each joke once in ID order, charging all 140 ratings to the budget. Test all jokes at rating 140. Then use the [single-pull policies](#allocation-scores) and test after each subsequent rating. The Numba implementation caches $L/n$ and $\sqrt{G}$ and updates only the selected joke. For exact replay the policy generator consumes a uniform draw on every active round, even during initialization. After initialization e-PS also draws one normal per eligible arm in index order. The watermark implementation uses the same draw order.

**Pairing.** For zero-based trial $r$, take the first uint32 from `SeedSequence([2026, r, j]).generate_state(1)`. Index $j=0$ gives data seed $d_r$. Reinitialize `default_rng([d_r, k])` for each zero-based arm $k$ under each policy. Thus the same local draw is shared across policies even if pulled at different global times. Indices 1, 2 and 3 seed the Numba MT19937 policy draws for e-PS, Greedy and Uniform, respectively.

**Reporting.** The 11 rounded geometric [budgets](results/jester_bootstrap/config.json) are 140, 364, 949, 2,469, 6,428, 16,733, 43,558, 113,386, 295,155, 768,316 and 2,000,000. The endpoint was inferred from the figure axis. The [plot](joke/plot_jester.R) uses $\log T$ with pointwise normal bands. For each baseline, subtract its TPP from e-PS TPP within each trial and report the mean difference plus or minus $1.96$ times the sample standard deviation of differences divided by $\sqrt{200}$.

The [archived runner](results/jester_bootstrap/source/joke/run_jester.py) also supported split samples. The saved run used the full bootstrap, now the only mode. See the [data and reference loop](joke/jester.py), [accelerator](joke/accelerator.py), [runner](joke/run_jester.py) and [replay tests](tests/test_jester.py).

## Watermark detection

**Full protocol.** Generate five pools with [OPT-1.3B](watermark/download_model.py) at revision `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62`, one per temperature $0.5,0.575,0.65,0.725,0.8$. For each of [20 prompts](watermark/prompts.json), repeat five groups of two watermarked and eight null streams, giving 1,000 streams and 200 alternatives per pool. Default batches contain up to 20 streams. Use the full temperature-scaled softmax with no top-$k$ or top-$p$ truncation. Suppress the end-of-sequence (EOS) token through token 199. Count the EOS token if drawn and stop by token 1,200. The model uses float32 on CPU and float16 on CUDA or MPS, with float32 logits for temperature scaling and softmax, then float64 normalization, categorical sampling and pivot arithmetic.

**Token and pivot.** Given probabilities $p$, sample $W$ by inverse CDF and draw a fresh independent uniform $U$. Set $Z=U$ for null streams and $Z=\exp(p_W\log U)$ for watermarked streams. This samples the selected coordinate of the Gumbel-max construction directly. Detection uses stored pivots. The generator bounds $U$ and $Z$ using the two floating-point neighbors just inside $(0,1)$ and forces the last cumulative probability to one. With $\lambda=0.25$, the detector uses nested `log1p` calls to compute

$$
g(Z)=\log\!\left(1-\lambda[1+\log(1-Z)]\right).
$$

The null model requires a uniform selected pivot conditional on the information available before that read. Then $\mathbb E[\log(1-Z)]=-1$, so the multiplicative increment has mean one. The policy uses the pivots associated with generated tokens. It does not recover them from the text alone.

**Calibration.** For each stream, use the first 50 increments only for calibration. Compute their sample variance $s_k^2$ with divisor 49. Start log evidence at zero and sum $g(Z)$ from token 51 onward. The stitched rule uses $V_{k,n}=n s_k^2$ with $c=1$ and default variance multiplier 1. The 25,000 calibration tokens for 500 selected streams are outside the evaluation budget.

**Allocation and inference.** Draw 500 streams uniformly without replacement per trial, with no fixed count of alternatives. All three policies share this ordered subset. Take one evaluation token per stream and test all streams at read 500. Then use the same policy and e-BH update rules as Jester at $\alpha=0.1$. Consume each stream in order without recycling. Exhausted streams remain in e-BH but cannot be sampled. If all streams are rejected or exhausted, carry the state forward and record actual reads separately.

**Reporting.** The 14 rounded geometric checkpoints are 500, 700, 981, 1,374, 1,925, 2,697, 3,778, 5,293, 7,415, 10,387, 14,551, 20,383, 28,554 and 40,000 evaluation reads. The endpoint was inferred from the figure axis. The [plot](watermark/plot_watermark.R) uses a linear read axis and pointwise bands based on the conditional standard error.

For $P=5$ fixed pools and $R=40$ trials per pool, average the pool means equally. The reported conditional Monte Carlo SE is $P^{-1}\sqrt{\sum_p s_p^2/R}$, where $s_p^2$ is the within-pool sample variance of TPP, FDP or the paired TPP difference. Also report the sample SD of pool means divided by $\sqrt P$. The paired intervals use $\pm1.96$ conditional SEs. Repetitions reuse the same generated pools.

**Seeds.** Both stages derive a uint32 as in Jester. Generation uses `[2026, pool, prompt, stream]` for PCG64. Evaluation uses `[2026, pool, trial, j]`, with $j=0$ for PCG64 subset selection and $j=1,2,3$ for the three Numba policies. Consequently, for trial indices 0–19, subset selection reuses the PCG64 seed of stream 0 from the matching prompt. Across the five default pools, 100 of 200 subset seeds coincide with generation seeds. Of those 100 subsets, 61 include the matching stream. This identifies shared randomness. Its effect on the estimates is unknown.

**Saved pilot.** The [checked-in run](results/watermark_pilot/config.json) used only temperatures 0.5 and 0.8, two prompts, 20 streams per pool (four watermarked), 200 tokens each, 16 sampled streams, 100 trials per pool and ten budgets from 16 to 1,500 reads. Its [validation](results/watermark_pilot/validation.json) passed the state checks. The peak mean FDP across checkpoints was 0.125 for e-PS, 0.365 for Greedy and 0.125 for Uniform, each above 0.1. These are descriptive results for two fixed pilot pools. The full five-pool experiment has no saved results here.

See the [generator](watermark/generate.py), [detector](watermark/core.py), [accelerator](watermark/accelerator.py), [runner and summaries](watermark/run.py) and [sampler and replay tests](tests/test_watermark.py).

## Differences from the draft

The [December 16 draft](draft/main.pdf) describes several versions of the experiments. The numerical choices above follow the runnable code. The figure matches below come from the local manuscript audit's comparison of decoded plot content and archived run configurations (`output/pdf/main-audit-evidence.zip`, files `checks.txt`, `manifest.csv` and `protocols/`). That local archive is separate from the versioned results. The draft's SHA-256 starts with `096be364269b`.

| Draft location | What differs | Version documented here |
|---|---|---|
| Algorithm 1, p. 8 | Line 12 uses $t>r_0K$, which skips the test at the end of warm-up. | Keep the rejection set empty for $t<r_0K$ and first test at $t=r_0K$, as required by the crossing argument on p. 25. Galaxy Zoo then tests at phase boundaries. |
| Eq. (34), D.1–D.2, pp. 45–46 | The text calls the variance input an average, the examples mix sums and averages, and the logarithm omits the division by $c$. The UCB expression uses time $t$ quantities. | Use cumulative $V$, $W/c$ inside $\log_2$, and the state at $t-1$ for both scores. At the Galaxy Zoo floor $W=c=1/4$, the printed $\log(1+\log_2 W)$ is undefined. The code gives zero for this term. |
| Figure 1, p. 3 | The embedded figure uses the archived 500-trial run. Its left panel crosses a mean curve. | [Current Figure 1](output/pdf/intro/figure1.pdf) uses 200 trials. Average TPP first, then invert it. |
| Figures 2–5 and 9–12, pp. 16–18 and 47–48 | The captions specify 200 trials. The embedded plots match the archived 500-trial simulations. | The [current figure index](results/simulation/figure_index.json) maps the 200-trial Oracle, Adaptive, UCB and BH outputs. Figures 3, 5 and 12 show capped-stop FDR. |
| Figure 6, §7.1 | The earlier Galaxy Zoo run used $4K\zeta(2)/\delta$ inside the log. The text omits the batch allocation. | The [current run](results/galaxyzoo/results_summary.json) uses $8K\zeta(2)/\delta$, 32 score draws and phases of up to 2,048 votes. The two panels report TPR and FDR. |
| Figure 7, §7.2 | The embedded plot used 500 shuffled splits at $\alpha=0.05$. The first half of each joke's ratings defined its label, the rest supplied draws, and the score variance was $V/n^2$. | The [current run](results/jester_bootstrap/config.json) uses all ratings for both truth and resampling, 200 trials at $\alpha=0.10$ and the stitched score variance. |
| Figure 8, §7.3 | The draft states 100 trials per pool and fixed $v=1.1\widehat\sigma_k^2$. Its 2 marked and 8 null streams per prompt would total 200 per pool. Full trial arrays for the figure are unavailable. | The runner defaults to 40 trials per pool, 10 marked and 40 null streams per prompt, and stitched exploration with $V=n\widehat\sigma_k^2$. Setting the holdout multiplier to 1.1 still applies stitching. Only the pilot is archived here. |
| Figure 13, D.4 | The caption reports 500 trials. The variance expression indexes the schedule by global time. | The [matching betting run](results/betting/gaussian_d1/config.json) used 200 trials and local pull indices. Panels show fixed-budget TPR and FDR, mean capped time and capped-stop FDR. |
| Figure 14, D.5 | The text alternates between $a$ and $\widetilde\kappa$. | Both panels match the [saved sweep](results/sensitivity/analysis/analysis_metadata.json) of $a$ with 200 trials per setting and coefficient. |

## Reproduction and checks

Use Python 3.12 (verified with 3.12.16), [NumPy 2.3.5, SciPy 1.18.1 and Numba 0.68.0](requirements.txt). The [R environment check](check_environment.R) tests the six plotting package versions and Times New Roman Regular. The saved plotting environment uses R 4.6.0. Watermark generation additionally uses [PyTorch 2.8.0 and Transformers 4.56.2](watermark/requirements.txt). The [README](README.md#install) gives installation and data sources.

From the repository root, use fresh output paths. The commands below assume the external catalog and ratings CSV are under `data/`. The [wrapper](reproduce.py) checks the R environment, runs each experiment and its validation, then draws the individual figures. It defaults to eight workers for the three applications. The Galaxy Zoo runner uses processes, while Jester and watermark evaluation use threads with per-replication seeds. The introduction figure is a separate step.

```sh
python3.12 setup_env.py
Rscript --vanilla check_environment.R
.venv/bin/python -B -m unittest discover -s tests -v

.venv/bin/python reproduce.py simulation --output runs/simulation
.venv/bin/python intro.py --input runs/simulation/gaussian_d5 --output runs/intro
.venv/bin/python reproduce.py betting --output runs/betting
.venv/bin/python reproduce.py sensitivity --output runs/sensitivity
.venv/bin/python reproduce.py galaxyzoo --data data/gz2_hart16.csv.gz --output runs/galaxyzoo
.venv/bin/python reproduce.py jester --data data/jester_ratings.csv --output runs/jester
```

**Watermark generation and evaluation.** Choose a supported device explicitly. The example uses CUDA. The following commands show the full default design, including its seed reuse. Raw pools and model weights are external.

```sh
.venv/bin/python -m pip install -r watermark/requirements.txt
.venv/bin/python -m watermark.download_model
.venv/bin/python -m watermark.generate --device cuda --output data/watermark
.venv/bin/python reproduce.py watermark --data data/watermark --output runs/watermark
```

For a **new evaluation with separate seeds**, keep generation at 2026 and replace the final wrapper call with the two commands below. Setting the evaluation seed to 2027 eliminates the observed overlap with generation seeds for this grid and changes the evaluated subsets. This is an optional new run.

```sh
.venv/bin/python -m watermark.run --data data/watermark --seed 2027 --output runs/watermark_2027
Rscript --vanilla watermark/plot_watermark.R runs/watermark_2027
```

To generate the small pilot design, use `--device mps --pools 0 4 --prompt-count 2 --groups 1 --batch-size 10 --min-tokens 200 --max-tokens 200` with `watermark.generate` in a separate directory. Pass `--allow-nonpaper-sizes --arms 16 --trials 200 --horizon 1500 --points 10` to `watermark.run`. Use the saved pools and hashes when exact replay matters. Regenerating on different hardware may change the token probabilities.

### Files and numerical checks

- **Simulations.** Each setting directory contains `config.json`, `oracle_variance.csv`, `trials.npz`, `summary.csv`, `stopping_summary.csv` and `validation.json`. In the main run, each method stores $200\times10$ TPP and FDP arrays and $200\times50$ first-hit and capped arrays. e-value methods retain final per-arm counts, rejection masks and log evidence. Diagnostics add cumulative variances, log evidence after the second pull and its global time (missing evidence and time zero if never pulled twice). BH saves p-values and masks at all checkpoints. The [validator](bandit/validation.py) recomputes e-BH, recovers checkpoint metrics from crossings and checks BH against SciPy's adjusted p-values.
- **Likelihoods.** [Independent tests](tests/test_models.py) compare the univariate Student-t log ratio with SciPy densities and the multivariate ratio with direct integration over the chi-square scale. They also check the signed estimates, extreme arguments, quadrature convergence, first Adaptive updates and shared scale.
- **Applications.** Keep the `source/` snapshots and recorded hashes with the run. Replication files save arm counts, log evidence and rejection masks at checkpoints. The [Galaxy Zoo validator](galaxyzoo/validate_galaxy_zoo_iid_results.py) checks the raw catalog hash and reconstructs endpoint evidence for the first replication of each policy by default. [Jester](joke/validate_jester.py) checks the bootstrap labels, shared evidence and summary statistics. [Watermark](watermark/validate.py) checks pool hashes, calibration, finite prefixes, seeded subsets and read counts. Some saved configurations include absolute input paths. Resuming a run requires matching configuration, source and input fingerprints.
- **Uncertainty.** Validation checks arithmetic and saved states. Empirical FDR estimates can exceed the nominal target in finite samples. Pointwise Monte Carlo intervals quantify variation under the stated replication design and do not give simultaneous coverage over all budgets.

The following rounded e-PS endpoints describe the archived runs. Adaptive endpoints can change when all arms complete warm-up. The [simulation table](results/simulation/endpoint_summary.csv) also contains all comparators. Each row uses the final budget in the opening table.

| Setting | Mean TPP | Mean FDP |
|---|---:|---:|
| Gaussian, $d=1$, Oracle | 0.998 | 0.015833 |
| Gaussian, $d=1$, Adaptive | 0.843 | 0.012167 |
| Gaussian, $d=5$, Oracle | 1.000 | 0.016667 |
| Gaussian, $d=5$, Adaptive | 0.988 | 0.014167 |
| Student-t, $d=1$, Oracle | 0.995 | 0.018929 |
| Student-t, $d=1$, Adaptive | 0.829 | 0.010500 |
| Student-t, $d=5$, Oracle | 1.000 | 0.015595 |
| Student-t, $d=5$, Adaptive | 0.987 | 0.009167 |
| [Gaussian betting](results/betting/gaussian_d1/summary.csv) | 0.747 | 0.003833 |
| [Galaxy Zoo](results/galaxyzoo/metrics.csv) | 0.916829 | 0.00000996 |
| [Jester](results/jester_bootstrap/summary.csv) | 0.853636 | 0 |
| [Watermark pilot only](results/watermark_pilot/summary.csv) | 0.874583 | 0.125000 |
