# Deriving Coulomb stress changes

How does a six-component stress history become one signed Coulomb stress change? Start with a fixed receiver, then allow the slip direction or the entire plane to respond to the stress field. The numbered equations follow the main text of [Zhou, Wang & Zhang (2026), DynCFS](https://doi.org/10.1093/gji/ggaf534). The intermediate steps and Python example use the [DynCFS coordinate and unit conventions](conventions.md).

[Appendix A](appendix-a.md) derives the six stress components used below from cylindrical harmonics and evaluates their limits at zero epicentral distance.

## From a finite fault to the stress tensor

In a linear elastic model, sum the stress tensors from all source patches at a common receiver and time. For patch $j$ with rigidity $G_j$, area $A_j$ and slip $D_j$, the scalar moment is $M_{0j}=G_j A_j D_j$. Static synthesis scales each dislocation response by the patch geometry and slip. For dynamic synthesis, let $\mathbf K_j(t)$ be the six stress components for a unit moment with the patch mechanism, rotated to the receiver azimuth.

For a point inside a library cell, let $q$ denote source depth, receiver depth or epicentral distance. On each axis set $u_q=(q-q_0)/(q_1-q_0)$ and $w_q=(1-u_q,u_q)$. Linear interpolation along the three axes in succession gives

$$
\mathbf K_j(t)=\sum_{a,b,c=0}^{1}
 w_{z_s,a}w_{z_r,b}w_{R,c}\,\mathbf K_{j,abc}(t).
$$

The weights sum to one because each pair does. At an exact node only that node contributes. In `_interpolated_stress` a usable pre-P interval also allows removal of the component means before weighting. The underlying wave equations are derived for [QSEIS2027](https://zhou-jiangcheng.github.io/pygrnwang/backends/qseis2027-derivation.html) and [QSSP2027](https://zhou-jiangcheng.github.io/pygrnwang/backends/qssp2027-derivation.html).

Resample the source time function $s_j$ to the output interval $\Delta t$. Leading zeros carry the rupture delay. Normalize the moment rate so its discrete integral equals $M_{0j}$ and convolve component by component. Before optional corrections, the earthquake perturbation is

$$
\dot M_j[k]=\frac{M_{0j}s_j[k]}{\Delta t\sum_m s_j[m]},
\qquad
\Delta\boldsymbol\sigma_e[i]=\Delta t
\sum_j\sum_{k=0}^{i}\mathbf K_j[i-k]\,\dot M_j[k].
$$

`synthesize_dynamic_stress` skips zero moments and zero-integral source functions. Static and dynamic calculations use the same projection below. With a time-dependent receiver orientation, sum the tensors **before** finding the optimal plane, since optimizing each patch separately would select different planes.

## Friction and pore pressure

Take tension as positive, so that a positive normal stress change unclamps the fault. In the paper's convention the effective normal term is $\sigma_n-p$ with Biot coefficient one. On the same plane and slip direction, subtract the initial value of $\tau+\mu(\sigma_n-p)$ from its final value at constant friction $\mu$. This gives

$$
\Delta\mathrm{CFS}=\Delta\tau+\mu(\Delta\sigma_n-\Delta p).
\tag{1}
$$

For an undrained isotropic medium the paper uses Skempton coefficient $B$ and the mean stress perturbation

$$
\Delta\sigma_m=\tfrac13\operatorname{tr}(\Delta\boldsymbol\sigma_e),
\qquad \Delta p=B\,\Delta\sigma_m .
$$

Alternatively, if $\Delta p=c\,\Delta\sigma_n$ with constant $c$, factor out $\Delta\sigma_n$ in (1). The apparent friction is $\mu'=\mu(1-c)$, giving

$$
\Delta\mathrm{CFS}=\Delta\tau+\mu'\Delta\sigma_n .
\tag{2}
$$

The reduction $\mu'=\mu(1-B)$ follows when $\Delta\sigma_m=\Delta\sigma_n$. In general, a zero normal change can coexist with a nonzero trace. Use (1) in that case. In DynCFS, use `mu_f` and a nonzero `B_pore` for explicit pressure, or pass $\mu'$ as `mu_f` with `B_pore=0` for (2). Including the same pressure effect twice changes the result.

## Resolving traction on a fixed receiver

For `optimal_type=0`, take strike $\alpha$ clockwise from north, dip $\delta$ and rake $\lambda$. DynCFS accepts angles in degrees. In north–east–down (NED) coordinates, the strike direction $\mathbf u$, up-dip direction $\mathbf v$ and upward normal $\mathbf n$ are

$$
\begin{aligned}
\mathbf u&=(\cos\alpha,\sin\alpha,0)^T,\\
\mathbf v&=(\cos\delta\sin\alpha,-\cos\delta\cos\alpha,-\sin\delta)^T,\\
\mathbf n&=\mathbf u\times\mathbf v
=(-\sin\delta\sin\alpha,\sin\delta\cos\alpha,-\cos\delta)^T .
\end{aligned}
$$

The slip direction $\mathbf d=\mathbf u\cos\lambda+\mathbf v\sin\lambda$ has unit length and $\mathbf d^T\mathbf n=0$. Cauchy's traction relation gives the force change per unit area. Taking its scalar products with $\mathbf n$ and $\mathbf d$ gives the two contributions to (1).

$$
\Delta\mathbf T_n=\Delta\boldsymbol\sigma_e\,\mathbf n .
\tag{3}
$$

$$
\Delta\sigma_n=\mathbf n^T\Delta\mathbf T_n
=\mathbf n^T\Delta\boldsymbol\sigma_e\mathbf n .
\tag{4.1}
$$

$$
\Delta\tau=\mathbf d^T\Delta\mathbf T_n
=\mathbf d^T\Delta\boldsymbol\sigma_e\mathbf n .
\tag{4.2}
$$

Reversing $\mathbf d$ alone changes the sign of $\Delta\tau$. Reversing both vectors leaves (4.1) and (4.2) unchanged. This explains the sign convention in `plane2nd`. Replacing (4.2) with the magnitude of the shear traction would lose the sign of loading along the chosen rake.

## How QSSP truncation affects a fixed receiver

Compare two [QSSP2027 truncations](configuration.md) on the same grid.
Use $\delta$ for their difference and represent each rotated, baseline-corrected
unit-moment response as a symmetric matrix $\mathbf K_{jb}$ at node $b$ for
patch $j$. With identical moment rates and nonnegative interpolation weights
$w_{jb}$, subtract the two convolutions and apply the triangle inequality.
Before optional tail or zero-frequency processing this gives

$$
\begin{aligned}
\delta\Delta\boldsymbol\sigma_e[i]
 &=\Delta t\sum_{j,k}\dot M_j[k]
   \sum_b w_{jb}\,\delta\mathbf K_{jb}[i-k],\\
\max_i\|\delta\Delta\boldsymbol\sigma_e[i]\|_F
 &\le \sum_j\left(\Delta t\sum_k|\dot M_j[k]|\right)
    \sum_b w_{jb}\max_i\|\delta\mathbf K_{jb}[i]\|_F.
\end{aligned}
$$

Here $\|\cdot\|_F$ is the Frobenius norm of the full tensor, so the three
off-diagonal components each enter twice in its square. For a nonnegative
source time function the first factor in parentheses equals $M_{0j}$.
By stress symmetry, equations (1), (4.1) and (4.2) give a single double
contraction on a fixed plane with prescribed rake,

$$
\begin{aligned}
\mathbf P&=\tfrac12(\mathbf d\mathbf n^T+\mathbf n\mathbf d^T)
  +\mu\left(\mathbf n\mathbf n^T-\tfrac B3\mathbf I\right),\\
\delta\Delta\mathrm{CFS}[i]&=\mathbf P:\delta\Delta\boldsymbol\sigma_e[i].
\end{aligned}
$$

The shear and normal terms are orthogonal because $\mathbf d^T\mathbf n=0$.
Their squared norms are $1/2$ and $\mu^2(1-2B/3+B^2/3)$ since
$\|\mathbf n\mathbf n^T\|_F^2=1$ and $\|\mathbf I\|_F^2=3$.
Cauchy–Schwarz therefore yields

$$
|\delta\Delta\mathrm{CFS}[i]|
\le \sqrt{\tfrac12+\mu^2(1-2B/3+B^2/3)}
\,\|\delta\Delta\boldsymbol\sigma_e[i]\|_F .
$$

This bounds an **absolute** change in Pa between two runs. Opposing slip
contributions or nearly cancelling shear and normal terms can leave a small
ΔCFS. A spectral tolerance alone cannot guarantee the same relative error in
ΔCFS. For optimized receiver orientations, compare the final histories and
the selected orientations separately.

At equal depth the point-source response is singular at zero epicentral
distance. If this grid node $b_0$ has $w_{jb_0}>0$, the first bound includes
$w_{jb_0}\max_i\|\delta\mathbf K_{jb_0}[i]\|_F$. Even for a receiver away
from the source, that term can be sensitive to the cutoff. Comparing two
finite truncations still quantifies the change in ΔCFS, but cannot establish
a finite point-source stress at the singularity.

## Selecting a slip direction from total stress

Define the absolute Coulomb failure stress on a candidate plane and the full stress tensor at the receiver by

$$
\mathrm{CFS}=\tau+\mu(\sigma_n-p),
\tag{5}
$$

$$
\boldsymbol\sigma(t)=\boldsymbol\sigma_t+\Delta\boldsymbol\sigma_e(t).
\tag{6}
$$

Here $\boldsymbol\sigma_t$ denotes the tectonic background. The orientation maximizes (5) for (6). Once selected, hold that orientation fixed for both terms of the stress difference. The reported $\Delta\mathrm{CFS}$ therefore uses (3)–(4.2) with **only the earthquake perturbation**. Maximizing the initial and final CFS separately could give two different planes.

For `optimal_type=1` the normal is prescribed. Let $\mathbf t=\boldsymbol\sigma\mathbf n$. Its normal part is orthogonal to every admissible slip direction. The Cauchy–Schwarz inequality gives

$$
\mathbf t_\parallel=(I-\mathbf n\mathbf n^T)\mathbf t,\qquad
\mathbf d^T\mathbf t=\mathbf d^T\mathbf t_\parallel
\le \|\mathbf t_\parallel\|.
$$

For nonzero tangential traction equality requires $\mathbf d=\mathbf t_\parallel/\|\mathbf t_\parallel\|$. In the strike and up-dip basis the optimal rake is

$$
\lambda_*=\operatorname{atan2}(\mathbf v^T\mathbf t,\mathbf u^T\mathbf t).
$$

This mode needs the full tectonic tensor. If the total shear vanishes within roundoff, no rake is preferred. DynCFS then uses the strike direction, $\lambda_*=0^\circ$, to project the earthquake perturbation.

## Why two conjugate planes maximize CFS

For `optimal_type=2` with a full tectonic stress tensor (`tectonic_stress_type=1`), diagonalize the symmetric tensor (6). With prescribed axes (type 2), use those directions directly. Let $\sigma_1\le\sigma_2\le\sigma_3$ be its principal stresses, with orthonormal axes $\mathbf n_1,\mathbf n_2,\mathbf n_3$. With tension positive, $\sigma_1$ is the most compressive. Define $w_i=(\mathbf n_i^T\mathbf n)^2$. Then $\sum_i w_i=1$, $\sigma_n=\sum_i w_i\sigma_i$ and

$$
\|\mathbf t_\parallel\|^2
=\mathbf n^T\boldsymbol\sigma^2\mathbf n-\sigma_n^2
=\sum_i w_i\sigma_i^2-\sigma_n^2 .
$$

For every eigenvalue, $(\sigma_i-\sigma_1)(\sigma_3-\sigma_i)\ge0$. Multiply by $w_i$, sum and rearrange to obtain

$$
\|\mathbf t_\parallel\|^2\le
(\sigma_3-\sigma_n)(\sigma_n-\sigma_1)
=r^2-(\sigma_n-\sigma_0)^2 ,
$$

$$
r=\tfrac12(\sigma_3-\sigma_1),\qquad
\sigma_0=\tfrac12(\sigma_3+\sigma_1).
$$

This is the outer Mohr circle. At fixed $\sigma_n$ the maximum in (5) lies on its boundary because larger shear in the slip direction increases CFS. For distinct eigenvalues equality requires $w_2=0$. Write $\mathbf n=\mathbf n_3\cos\varphi+\mathbf n_1\sin\varphi$ and use the tangent $\mathbf n_3\sin\varphi-\mathbf n_1\cos\varphi$ to define signed shear. Projection gives

$$
\tau=(\sigma_3-\sigma_1)\sin\varphi\cos\varphi=r\sin 2\varphi ,
\tag{7.1}
$$

$$
\sigma_n=\sigma_3\cos^2\varphi+\sigma_1\sin^2\varphi
=\sigma_0+r\cos 2\varphi .
\tag{7.2}
$$

On the upper semicircle insert (7.1)–(7.2) into (5). Put $\gamma=\operatorname{atan2}(1,\mu)$, so $\cos\gamma=\mu/\sqrt{1+\mu^2}$ and $\sin\gamma=1/\sqrt{1+\mu^2}$. The cosine difference identity combines the shear and friction terms into

$$
\mathrm{CFS}=r\sqrt{1+\mu^2}\cos(2\varphi-\gamma)
+\mu(\sigma_0-p).
\tag{8}
$$

The maximum occurs at $2\varphi=\gamma$. Reflecting the normal and reversing the signed tangent on the lower semicircle gives the other solution. Thus

$$
\varphi_\pm=\pm\theta,\qquad
\theta=\tfrac12\operatorname{atan2}(1,\mu).
\tag{9}
$$

At $\mu=0$ the angle is $45^\circ$. Plane-independent $p$ shifts (8) by the same amount for every plane. The paper uses physical friction $\mu$ for (9) even when apparent friction $\mu'$ is used for (2). DynCFS uses the **same** `mu_f` for both operations. If the two coefficients differ, determine the planes with $\mu$ and recompute (2) from the returned normal and shear changes using $\mu'$.

## Transforming the plane and slip back to NED

Form the orthogonal matrix $Q=[\mathbf n_3,\mathbf n_2,\mathbf n_1]$ in descending order of principal stress. Transform the two normals, subtract the normal traction, and normalize the remaining tangent.

$$
\mathbf n_\pm=Q(\cos\theta,0,\pm\sin\theta)^T ,
\tag{10}
$$

$$
\mathbf D_\pm=\boldsymbol\sigma\mathbf n_\pm
-(\mathbf n_\pm^T\boldsymbol\sigma\mathbf n_\pm)\mathbf n_\pm ,
\tag{11.1}
$$

$$
\mathbf d_\pm=\mathbf D_\pm/\|\mathbf D_\pm\|.
\tag{11.2}
$$

For $\sigma_3>\sigma_1$ and finite nonnegative friction, substitution gives $\mathbf D_\pm=r\sin(2\theta)\,Q(\sin\theta,0,\mp\cos\theta)^T$. The positive scalar cancels in (11.2). This explains why the code can use

$$
\mathbf d_\pm=Q(\sin\theta,0,\mp\cos\theta)^T .
$$

A repeated principal stress leaves its eigenspace basis nonunique. In a hydrostatic state $r=0$, the shear vanishes on every plane and (11.2) cannot identify a unique slip direction. Eigenvector signs may also exchange the two labels. A paired reversal of normal and slip leaves the projections invariant.

With `tectonic_stress_type=1` the full tensor determines the axes at each sample. With type 2, supply orthogonal axes in **ascending** principal stress order as azimuth and plunge pairs. An axis with azimuth $a$ and downward plunge $h$ is $(\cos h\cos a,\cos h\sin a,\sin h)^T$. These axes remain fixed. DynCFS reverses the input order to form $Q$.

### Why the program returns one Coulomb change

The static and dynamic optimal-plane routines return both pairs of normal and shear changes. The single $\Delta\mathrm{CFS}$ is evaluated on the **second** plane. To check the result, put $W=\mathbf n_3^T\Delta\boldsymbol\sigma_e\mathbf n_1$. Expanding (4.1)–(4.2) for the two signs gives

$$
\begin{aligned}
\Delta\sigma_{n,+}-\Delta\sigma_{n,-}&=2W\sin 2\theta,\\
\Delta\tau_+-\Delta\tau_-&=-2W\cos 2\theta .
\end{aligned}
$$

Because (9) implies $\cos 2\theta=\mu\sin 2\theta$, the two terms cancel in (1) for the same friction and plane-independent pressure. The individual projections can differ while both Coulomb changes agree to rounding. If the projection uses a different $\mu'$ in (2), the difference becomes $2W(\mu'-\mu)\sin 2\theta$. In that case evaluate both planes separately.

## A numerical check using the paper's stress tensor

Equation (12) is the static stress perturbation in the paper's verification example, in Pa. The paper orders the axes east, north and up (ENZ).

```{math}
:no-wrap:

\[
\Delta\boldsymbol\sigma_e^{\mathrm{ENZ}}=
\begin{bmatrix}
2603 & -2029 & -545\\
-2029 & -2557 & -1671\\
-545 & -1671 & 185
\end{bmatrix}.
\tag{12}
\]
```

To express both indices in NED coordinates, swap the first two axes and reverse the third. The trace stays invariant. The two vertical shear terms change sign.

$$
P=\begin{bmatrix}0&1&0\\1&0&0\\0&0&-1\end{bmatrix},
\qquad
\Delta\boldsymbol\sigma_e^{\mathrm{NED}}
=P\,\Delta\boldsymbol\sigma_e^{\mathrm{ENZ}}P^T .
$$

In `[NN, NE, ND, EE, ED, DD]` order this gives `[-2557, -2029, 1671, 2603, 545, 185]` Pa. As a separate projection check, choose a vertical north-striking receiver with rake zero. Its normal points east and slip points north. With $\mu=0.8$ and $B=0.5$, the mean stress change is $(2603-2557+185)/3=77$ Pa. Equations (1) and (4.1)–(4.2) give

$$
\Delta\mathrm{CFS}=-2029+0.8(2603-0.5\times77)=22.6\ \mathrm{Pa}.
$$

```python
import numpy as np
from dyncfs.cfs_static import cal_cfs_static_single_point_fix_fm

stress = [-2557, -2029, 1671, 2603, 545, 185]
n, d, normal, shear, cfs = cal_cfs_static_single_point_fix_fm(
    [0, 90, 0], stress, mu_f=0.8, B_pore=0.5
)
np.testing.assert_allclose([normal, shear, cfs], [2603, -2029, 22.6])
```

Use the same perturbation to check the conjugate planes. Fix the axes of minimum, intermediate and maximum principal stress along down, east and north, respectively. With $B=0$, the normal changes differ by about 2610 Pa, yet using the same friction gives $\Delta\mathrm{CFS}=-2704.54$ Pa on each plane.

```python
from dyncfs.cfs_static import cal_cfs_static_single_point_opt_plane

first, second, cfs = cal_cfs_static_single_point_opt_plane(
    stress, tectonic_stress_type=2,
    tectonic_stress=[0, 90, 90, 0, 0, 0], mu_f=0.8, B_pore=0
)
for n, d, normal, shear in (first, second):
    np.testing.assert_allclose(shear + 0.8 * normal, cfs)
np.testing.assert_allclose(cfs, -2704.54, atol=0.005)
```

## Comparing stress fields and waveforms

At a common receiver let $C_{\rm uni}$ and $C_{\rm lay}$ be the Coulomb changes for a uniform half-space and a layered model. The paper divides the absolute difference by the larger absolute change, making the measure symmetric under exchange of the two models.

$$
\Delta_R=\frac{|C_{\rm uni}-C_{\rm lay}|}
{\max(|C_{\rm uni}|,|C_{\rm lay}|)} .
\tag{13}
$$

If both changes vanish, the ratio is undefined. A large ratio in a weak-stress region can still correspond to a small absolute difference. Report the stress amplitude alongside it.

For the spatial discretization test, $\sigma_{\rm ref}(t_i)$ is the arithmetic mean of the 25 subfault solutions for one stress component at sample $i$. For the same component, receiver and time window, the expression printed in the paper is

$$
\mathrm{misfit}=
\frac{\sum_i [\sigma(t_i)-\sigma_{\rm ref}(t_i)]^2}
     {\sum_i [\sigma_{\rm ref}(t_i)]^2}.
\tag{14}
$$

The text describes a normalized RMS difference. The printed (14) is a ratio of sums of squares. Dividing the RMS of the residual by the RMS of a nonzero reference gives $\sqrt{\mathrm{misfit}}$, because the common sample count cancels. State which quantity is used when comparing numerical values.

## From equations to code

| Calculation | Equations | Implementation |
| --- | --- | --- |
| Interpolate and sum the dynamic stress tensor | Before (3) | [`cfs_dynamic.py`](https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/dyncfs/cfs_dynamic.py) · `_interpolated_stress`, `synthesize_dynamic_stress` |
| Resolve the fixed fault and apply friction | (1)–(4.2) | [`cfs_static.py`](https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/dyncfs/cfs_static.py) · `cal_cfs_static_single_point_fix_fm`, `cal_coulomb_failure_stress_poroelasticity` |
| Optimize rake on a prescribed plane | (5), (6), (11.1)–(11.2) | `cal_cfs_static_single_point_opt_rake`, `cal_cfs_dynamic_single_point_opt_rake` |
| Find conjugate planes | (5)–(11.2) | `cal_cfs_static_single_point_opt_plane`, `cal_cfs_dynamic_single_point_oop` |

For inputs and saved quantities, see [configuration](configuration.md), the [Python API](api/index.md) and [validation](validation.md).
