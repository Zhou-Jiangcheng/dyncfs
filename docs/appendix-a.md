# Appendix A · Deriving the six stress components

A layered-medium solver propagates three displacement components and three tractions across horizontal interfaces. How do we obtain all six entries of the symmetric stress tensor at a buried receiver? The tractions supply three entries directly. Horizontal derivatives of the displacement and the constitutive law supply the other three. The result is the unit-moment response $\mathbf K_j$ in the [Coulomb stress derivation](derivation.md).

This derivation follows Appendix A, pp. 14–16 of [Zhou, Wang & Zhang (2026), *DynCFS*](https://doi.org/10.1093/gji/ggaf534), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Equation numbers identify the corresponding steps in the paper. The local basis, radiation weights and on-axis limits are derived explicitly below. Differences from the printed expressions are identified where they arise.

## Cylindrical harmonics in a layered medium

Work at one frequency in a horizontally layered isotropic solid. Place the vertical axis through the source. Let $z$ point up, $r$ point radially outward and $\theta$ increase counterclockwise from east as seen from above. Thus $(\mathbf e_r,\mathbf e_\theta,\mathbf e_z)$ is right-handed. The geographic azimuth $\alpha$ used by the readers increases clockwise from north, so $\theta=\pi/2-\alpha$ modulo $2\pi$.

The material parameters depend only on depth. Separate the horizontal Helmholtz equation $(\nabla_h^2+k^2)Y=0$ using $Y=R(r)A(\theta)$. Periodicity forces $A=e^{im\theta}$ with integer $m$. The radial equation becomes Bessel's equation in $x=kr$. Regularity at the axis selects $J_m$ for the transform basis.

$$
Y=Y_k^m(r,\theta)=J_m(kr)e^{im\theta}.
\tag{A1}
$$

```{math}
:no-wrap:

\[
\begin{aligned}
\partial_r^2Y+r^{-1}\partial_rY-m^2Y/r^2&=-k^2Y,\\
\partial_\theta^2Y&=-m^2Y .
\end{aligned}
\tag{A2}
\]
```

With a prime denoting differentiation with respect to the entire argument $x$, the chain rule gives

$$
\partial_rY=kJ_m'(x)e^{im\theta},\qquad
\partial_\theta Y=imJ_m(x)e^{im\theta}.
\tag{A3}
$$

For $k>0$, the vertical field, the normalized horizontal gradient and its in-plane rotation define three vector harmonics. The order of the cross product fixes the sign of the transverse term.

```{math}
:no-wrap:

\[
\begin{aligned}
\mathbf Z&=\mathbf e_zY,\\
\mathbf R&=k^{-1}\nabla_hY
=\mathbf e_r\frac{\partial_rY}{k}
 +\mathbf e_\theta\frac{\partial_\theta Y}{kr},\\
\mathbf T&=\mathbf R\times\mathbf e_z
=\mathbf e_r\frac{\partial_\theta Y}{kr}
 -\mathbf e_\theta\frac{\partial_rY}{k}.
\end{aligned}
\tag{A4}
\]
```

Equation (A2) implies $\nabla_h\cdot\mathbf R=-kY$ and $\nabla_h\cdot\mathbf T=0$. Also $(\nabla\times\mathbf T)_z=kY$. These identities will remove radial derivatives from the strain calculation. Suppress the frequency, depth and wavenumber arguments of the coefficients. For one harmonic, write

$$
\mathbf f=U_m\mathbf Z+V_m\mathbf R+W_m\mathbf T
=f_z\mathbf e_z+f_r\mathbf e_r+f_\theta\mathbf e_\theta .
\tag{A5}
$$

Substituting (A3) into (A4) gives the local components

```{math}
:no-wrap:

\[
\begin{aligned}
f_z&=U_mY,\\
f_r&=\left[V_mJ_m'(x)+iW_m\,mJ_m(x)/x\right]e^{im\theta},\\
f_\theta&=\left[iV_m\,mJ_m(x)/x-W_mJ_m'(x)\right]e^{im\theta}.
\end{aligned}
\tag{A6}
\]
```

## Adjacent Bessel orders and angular phase

Add and subtract $J_{m-1}=mJ_m/x+J_m'$ and $J_{m+1}=mJ_m/x-J_m'$ to obtain

$$
J_m'(x)=\tfrac12[J_{m-1}(x)-J_{m+1}(x)],
\tag{A7.1}
$$

$$
\frac{m}{x}J_m(x)=\tfrac12[J_{m-1}(x)+J_{m+1}(x)] .
\tag{A7.2}
$$

Writing (A7.2) this way avoids division by $m$ for the axisymmetric mode. For any pair of amplitudes $a,b$, collect the two orders in

$$
P(a,b)=\tfrac12(a+ib)J_{m-1}(x)e^{im\theta},\qquad
Q(a,b)=\tfrac12(a-ib)J_{m+1}(x)e^{im\theta}.
$$

Let $\mathcal R(a,b)=P(a,b)-Q(a,b)$ and $\mathcal T(a,b)=i[P(a,b)+Q(a,b)]$. Regrouping (A6) now gives

$$
f_z=U_mY,\quad f_r=\mathcal R(V_m,W_m),\quad
f_\theta=\mathcal T(V_m,W_m).
\tag{A8}
$$

**Which angle belongs to each term?** In the rotating cylindrical basis both terms retain $e^{im\theta}$. In fixed east and north coordinates, $\mathbf e_r=(\cos\theta,\sin\theta)$ and $\mathbf e_\theta=(-\sin\theta,\cos\theta)$, so

$$
\begin{aligned}
f_E-if_N&=e^{-i\theta}(f_r-if_\theta)=2e^{-i\theta}P,\\
f_E+if_N&=e^{ i\theta}(f_r+if_\theta)=-2e^{ i\theta}Q.
\end{aligned}
$$

Thus the factors $e^{i(m-1)\theta}$ and $e^{i(m+1)\theta}$ printed in (A8) and (A11) describe the fixed horizontal pair. Using those phases as local components and rotating once more would count the rotation twice. Here (A8), (A11) and (A17) all use the local components defined in (A4)–(A6).

## From the six-component state to traction

Across a welded solid interface without a source, displacement $\mathbf u$ and traction $\mathbf t_z=\boldsymbol\sigma\mathbf e_z$ are continuous for a common choice of normal. The in-plane stresses can jump. Expand both vectors in the same basis, with the inverse Hankel measure $k\,dk$.

```{math}
:no-wrap:

\[
\begin{aligned}
\mathbf u&=\sum_m\int_0^\infty
(U_m\mathbf Z+V_m\mathbf R+W_m\mathbf T)\,k\,dk,\\
\mathbf t_z&=\sum_m\int_0^\infty
(E_m\mathbf Z+F_m\mathbf R+G_m\mathbf T)\,k\,dk .
\end{aligned}
\tag{A9}
\]
```

Pair each displacement coefficient with its traction coefficient. The first four entries form the P–SV system and the last two form the SH system.

$$
\mathbf y_m=(U_m,E_m,V_m,F_m,W_m,G_m)^T .
\tag{A10}
$$

Applying (A8) twice gives the integrand at the receiver, before the sum and integral in (A9). Hats below denote this single $(k,m)$ contribution.

```{math}
:no-wrap:

\[
\begin{aligned}
(\widehat u_z,\widehat\sigma_{zz})&=(U_mY,E_mY),\\
(\widehat u_r,\widehat\sigma_{zr})&=(\mathcal R(V_m,W_m),\mathcal R(F_m,G_m)),\\
(\widehat u_\theta,\widehat\sigma_{z\theta})&=(\mathcal T(V_m,W_m),\mathcal T(F_m,G_m)).
\end{aligned}
\tag{A11}
\]
```

This is the cylindrical expansion for a layered half-space. [QSEIS2027](https://zhou-jiangcheng.github.io/pygrnwang/backends/qseis2027-derivation.html) derives the depth propagation. [QSSP2027](https://zhou-jiangcheng.github.io/pygrnwang/backends/qssp2027-derivation.html) uses spherical harmonics for propagation. Both provide the physical stress components needed for fault projection.

## From four source families to any moment tensor

Use north, east, down (NED) for the symmetric source moment tensor $M$. Let $\mathbf e_1,\mathbf e_2,\mathbf e_3$ be the NED unit vectors and $D_{ij}=\mathbf e_i\mathbf e_j^T+\mathbf e_j\mathbf e_i^T$ for $i\ne j$. A unit off-diagonal entry means a pair of symmetric entries. The four reference tensors are

$$
M_{\rm exp}=I_3 ,
\tag{A12.1}
$$

$$
M_{\rm clvd}=\operatorname{diag}(-1/2,-1/2,1),
\tag{A12.2}
$$

$$
M_{\rm ds1}=D_{13},
\tag{A12.3}
$$

$$
M_{\rm ss1}=D_{12}.
\tag{A12.4}
$$

The isotropic source and vertical CLVD are invariant under horizontal rotation ($m=0$). The two vertical shear entries transform as a horizontal vector ($|m|=1$). The traceless horizontal pair transforms through twice the rotation angle ($|m|=2$). These are the orders of the **source radiation**. Taking horizontal components introduces the adjacent Bessel orders in (A8).

Two additional orientations complete the six-dimensional space of symmetric tensors. Put $M_{\rm ds2}=D_{23}$ and $M_{\rm ss2}=\operatorname{diag}(1,-1,0)$. Expand $M=\sum_j A_jM_j$. Taking the trace fixes the isotropic coefficient. Subtracting it from $M_{33}$ fixes the CLVD coefficient. The remaining diagonal difference and off-diagonal entries give the other four coefficients. This yields (A14) before we use it in (A13).

```{math}
:no-wrap:

\[
\begin{aligned}
A_{\rm exp}&=(M_{11}+M_{22}+M_{33})/3,\\
A_{\rm clvd}&=M_{33}-A_{\rm exp},\\
A_{\rm ds1}&=M_{13},\qquad A_{\rm ds2}=M_{23},\\
A_{\rm ss1}&=M_{12},\qquad A_{\rm ss2}=(M_{11}-M_{22})/2.
\end{aligned}
\tag{A14}
\]
```

### Rotating into the source–receiver plane

In NED coordinates form a radial unit vector $\mathbf a$ and a horizontal unit vector $\mathbf b$ to its right. Here $\mathbf b=-\mathbf e_\theta$ and down is $-\mathbf e_z$. With $c=\cos\alpha$ and $s=\sin\alpha$, set

$$
\mathbf a=(c,s,0)^T,\quad \mathbf b=(-s,c,0)^T,\quad
L=[\mathbf a,\mathbf b,\mathbf e_3],\quad M'=L^TML .
$$

Direct multiplication gives $M'_{13}=cM_{13}+sM_{23}$ and $M'_{23}=-sM_{13}+cM_{23}$. For the horizontal block, $c^2-s^2=\cos 2\alpha$ and $2cs=\sin 2\alpha$. In the QSEIS basis the four angular weights are

$$
\begin{aligned}
S_+&=(M'_{11}-M'_{22})/2\\
   &=A_{\rm ss1}\sin 2\alpha+A_{\rm ss2}\cos 2\alpha,\\
S_-&=M'_{12}=A_{\rm ss1}\cos 2\alpha-A_{\rm ss2}\sin 2\alpha,\\
D_+&=M'_{13}=A_{\rm ds1}\cos\alpha+A_{\rm ds2}\sin\alpha,\\
D_-&=-M'_{23}=A_{\rm ds1}\sin\alpha-A_{\rm ds2}\cos\alpha .
\end{aligned}
$$

Reflection in the vertical source–receiver plane reverses the transverse direction. A stress component with zero or two transverse indices is even. A component with one is odd. Each $G$ below is the normalized Green response for the **particular output component** at the chosen depths, distance and time. The even and odd responses have different traces. Superposition gives

$$
f_+=A_{\rm exp}G_{\rm exp}^{+}+A_{\rm clvd}G_{\rm clvd}^{+}
      +S_+G_{\rm ss}^{+}+D_+G_{\rm ds}^{+},
\tag{A13.1}
$$

$$
f_-=S_-G_{\rm ss}^{-}+D_-G_{\rm ds}^{-}.
\tag{A13.2}
$$

The paper labels these channels P–SV and SH. Here $+$ and $-$ specify reflection symmetry at the receiver. For instance, (A6) shows that the radial component may contain both $V_m$ and $W_m$.

**Azimuth check.** The printed dip-slip term in (A13.1) reads $A_{\rm ds1}\sin\theta+A_{\rm ds2}\cos\theta$. That expression agrees with $D_+$ when $\theta$ is measured from east. The other weights must also use a consistent angle. All four equations above use the north-clockwise $\alpha$ of `az_deg`. At $\alpha=0$, a unit $M_{ND}$ gives $(D_+,D_-)=(1,0)$ and a unit $M_{ED}$ gives $(0,-1)$. At $90^\circ$ the pairs become $(0,1)$ and $(1,0)$.

### How many independent traces are needed?

At each source depth, receiver depth and distance, an even output uses four source weights and an odd output uses two. For one observable with $n_+$ even and $n_-$ odd components the count is $4n_++2n_-$. The symbols $r,\theta,z$ here refer to the local cylindrical axes.

| Observable | Even | Odd | Independent traces |
| --- | --- | --- | --- |
| Displacement | $u_z,u_r$ | $u_\theta$ | $2\times4+2=10$ |
| Traction on a horizontal plane | $\sigma_{zz},\sigma_{zr}$ | $\sigma_{z\theta}$ | $2\times4+2=10$ |
| Full stress | $\sigma_{zz},\sigma_{zr},\sigma_{rr},\sigma_{\theta\theta}$ | $\sigma_{z\theta},\sigma_{r\theta}$ | $4\times4+2\times2=20$ |

The three tractions are already part of the full stress tensor. The 10-trace count for displacement alone cannot be used as a six-component stress library. In particular, a displacement value at a single distance does not determine its spatial derivatives.

## Recovering the three in-plane stresses

At a receiver in a solid, take the symmetric part of the displacement gradient. The basis derivatives $\partial_\theta\mathbf e_r=\mathbf e_\theta$ and $\partial_\theta\mathbf e_\theta=-\mathbf e_r$ produce the two curvature terms. The shear entries are tensor strains.

```{math}
:no-wrap:

\[
\begin{aligned}
\varepsilon_{zz}&=\partial_z u_z,\qquad
\varepsilon_{rr}=\partial_r u_r,\\
\varepsilon_{\theta\theta}&=(u_r+\partial_\theta u_\theta)/r,\\
2\varepsilon_{zr}&=\partial_r u_z+\partial_z u_r,\\
2\varepsilon_{z\theta}&=r^{-1}\partial_\theta u_z+\partial_z u_\theta,\\
2\varepsilon_{r\theta}&=\partial_r u_\theta
+r^{-1}\partial_\theta u_r-u_\theta/r .
\end{aligned}
\tag{A15}
\]
```

Let $\lambda,\mu$ be the Lamé parameters on the receiver side of the layer boundary. Here $\mu$ is the shear modulus, in Pa. Friction in the [fault projection](derivation.md) is dimensionless. With dilatation $\Theta=\operatorname{tr}\boldsymbol\varepsilon$, isotropic elasticity gives

$$
\sigma_{ij}=\lambda\delta_{ij}\Theta+2\mu\varepsilon_{ij}.
\tag{A16}
$$

### Off the axis

For $r>0$, put $P=P(V_m,W_m)$ and $Q=Q(V_m,W_m)$. In (A15), substitute $\widehat u_r=P-Q$, $\widehat u_\theta=i(P+Q)$ and $\partial_\theta\to im$. The numerator of the hoop strain is $P-Q-m(P+Q)$, hence

$$
\widehat\varepsilon_{\theta\theta}
=-\frac{(m-1)P+(m+1)Q}{r}.
\tag{A17.1}
$$

The two horizontal normal strains sum to the horizontal divergence. Only $\mathbf R$ contributes, since $\mathbf T$ is divergence-free. Thus

$$
\widehat\varepsilon_{rr}
=-kV_mY-\widehat\varepsilon_{\theta\theta}.
\tag{A17.2}
$$

For shear, use the vertical infinitesimal rotation $\omega_z=(\nabla\times\mathbf u)_z/2$. Subtract its cylindrical expression from (A15). The radial derivative of $u_\theta$ cancels, giving

$$
\varepsilon_{r\theta}-\omega_z
=(\partial_\theta u_r-u_\theta)/r,\qquad
\widehat\omega_z=kW_mY/2 .
$$

Substitution gives the final horizontal strain component

$$
\widehat\varepsilon_{r\theta}
=\frac{kW_mY}{2}+\frac{i}{r}[(m-1)P-(m+1)Q].
\tag{A17.3}
$$

### Eliminating the vertical derivative

The normal traction in (A11) fixes $\widehat\sigma_{zz}=E_mY$. Since $\widehat\Theta=\widehat\varepsilon_{zz}-kV_mY$, (A16) implies

$$
E_mY=(\lambda+2\mu)\widehat\varepsilon_{zz}-\lambda kV_mY,
\qquad
\widehat\Theta=\frac{E_m-2\mu kV_m}{\lambda+2\mu}Y .
$$

Combining this result with (A17) completes the stress tensor without differentiating a sampled waveform in depth.

$$
\begin{aligned}
\widehat\sigma_{rr}&=\lambda\widehat\Theta+2\mu\widehat\varepsilon_{rr},\\
\widehat\sigma_{\theta\theta}&=\lambda\widehat\Theta+2\mu\widehat\varepsilon_{\theta\theta},\\
\widehat\sigma_{r\theta}&=2\mu\widehat\varepsilon_{r\theta}.
\end{aligned}
$$

A check at each $(k,m)$ is $\operatorname{tr}\widehat{\boldsymbol\sigma}=(3\lambda+2\mu)\widehat\Theta$. Apply the sum and integral in (A9) to all six components and then the inverse frequency transform to obtain the stress history.

## The limit at zero epicentral distance

Take $r\to0$ with different source and receiver depths. This excludes the singular point source. A cylindrical basis has no unique azimuth on the axis, so keep the approach direction $\theta$ fixed until the final rotation. For $x=kr\to0$ use

$$
\begin{aligned}
J_0(x)&=1+O(x^2),\qquad J_{-1}(x)=-J_1(x),\\
J_1(x)&=x/2+O(x^3),\qquad J_2(x)=x^2/8+O(x^4),\\
J_3(x)&=x^3/48+O(x^5).
\end{aligned}
$$

In the following equations the hats denote limits of the same spectral contributions as in (A17). The three nonnegative source orders suffice for the real sine and cosine basis. In a complex expansion the negative orders follow from $J_{-m}=(-1)^mJ_m$ and the corresponding negative-order amplitudes.

### Axisymmetric sources, $m=0$

Here $P/r\to-k(V_0+iW_0)/4$ and $Q/r\to k(V_0-iW_0)/4$. The minus sign comes from $J_{-1}$. Equation (A17.1) reduces to $(P-Q)/r$. In (A17.3), $-i(P+Q)/r$ cancels $kW_0/2$.

$$
\widehat\varepsilon_{\theta\theta}=-kV_0/2,
\tag{A18.1}
$$

$$
\widehat\varepsilon_{rr}=-kV_0-\widehat\varepsilon_{\theta\theta}=-kV_0/2,
\tag{A18.2}
$$

$$
\widehat\varepsilon_{r\theta}=0.
\tag{A18.3}
$$

### Dip-slip order, $m=1$

The potentially singular $J_0/r$ is multiplied by $m-1=0$ before taking the limit. Both $J_2/r$ and $J_1$ vanish linearly with $r$. The three **horizontal strains** vanish even though the horizontal displacement can remain finite and nonzero.

$$
\widehat\varepsilon_{\theta\theta}=0,
\tag{A18.4}
$$

$$
\widehat\varepsilon_{rr}=0,
\tag{A18.5}
$$

$$
\widehat\varepsilon_{r\theta}=0.
\tag{A18.6}
$$

### Strike-slip order, $m=2$

Now $Q/r\to0$ and $J_2\to0$, while $P/r\to H$ with $H=k(V_2+iW_2)e^{2i\theta}/4$. Therefore

$$
\widehat\varepsilon_{\theta\theta}=-H,
\tag{A18.7}
$$

$$
\widehat\varepsilon_{rr}=H,
\tag{A18.8}
$$

$$
\widehat\varepsilon_{r\theta}=iH.
\tag{A18.9}
$$

**Check against the printed limits.** Equations (A18.1)–(A18.3) above use $J_{-1}=-J_1$ and the common local phase of (A6). They give equal horizontal normal strains and zero shear for an axisymmetric source. For $m=2$ the local phase is $e^{2i\theta}$, whereas the printed (A18.7) and (A18.9) contain $e^{i\theta}$. With $C$ the horizontal rotation from $(r,\theta)$ to $(E,N)$, the fixed-axis check is

$$
C\begin{bmatrix}H&iH\\ iH&-H\end{bmatrix}C^T
=\frac{k(V_2+iW_2)}{4}
\begin{bmatrix}1&i\\i&-1\end{bmatrix},
\qquad
C=\begin{bmatrix}\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta\end{bmatrix}.
$$

The approach angle cancels. This also provides a test for any implementation that treats a receiver directly above or below a source.

## From the local tensor to DynCFS

Assemble the six entries in the local order $(r,\theta,z)$. To express the tensor in east, north, up (ENU), rotate both indices. Then interchange the horizontal axes and reverse the vertical axis to obtain NED.

$$
B=\begin{bmatrix}
\sin\alpha&-\cos\alpha&0\\
\cos\alpha& \sin\alpha&0\\
0&0&1
\end{bmatrix},
\qquad
P_{\rm NED}=\begin{bmatrix}
0&1&0\\1&0&0\\0&0&-1
\end{bmatrix}.
$$

$$
\boldsymbol\sigma_{\rm ENU}=B\boldsymbol\sigma_{\rm local}B^T,\qquad
\boldsymbol\sigma_{\rm NED}
=P_{\rm NED}\boldsymbol\sigma_{\rm ENU}P_{\rm NED}^T .
$$

The columns of $B$ are the local unit vectors expressed in ENU. At $\alpha=0$ they point north, west and up. Native QSEIS uses north, east and down at this azimuth, so a native tensor requires the sign change $\operatorname{diag}(1,-1,-1)$ on both indices before using $B$. When the reader already returns rotated ENU stress, start with the second transformation.

In six-component storage the second transformation becomes

$$
[NN,NE,ND,EE,ED,DD]=[NN,EN,-NU,EE,-EU,UU].
$$

Each entry here denotes a stress component in Pa. In [`cfs_dynamic.py`](https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/dyncfs/cfs_dynamic.py), `_interpolated_stress` combines neighboring ENU responses. `synthesize_dynamic_stress` convolves and sums the patch contributions and converts the resulting time series to NED. The [main derivation](derivation.md) then resolves $\Delta\boldsymbol\sigma_e\mathbf n$ on the receiver. A nonzero vertical shear term changes sign once in the ENU-to-NED step.

### Matching the two readers

The source basis fixes the sign of each stored response. The following weights multiply responses in the order EX, SS, DS, CLVD for even components, and SS, DS for odd components. Use each row with its own library.

| Reader | Even weights | Odd weights |
| --- | --- | --- |
| [QSEIS2027](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_qseis2027.py) | $(A_{\rm exp},S_+,D_+,A_{\rm clvd})$ | $(S_-,D_-)$ |
| [QSSP2027](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_qssp2027.py) · `spgrn` | $(A_{\rm exp},S_+,-D_+,A_{\rm clvd})$ | $(-S_-,D_-)$ |

QSEIS2027 delegates the contraction to the [shared QSEIS reader](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_qseis2025.py). In the compact QSSP2027 stress path, [`_spgrn_weights`](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_spgrn2020.py) and [`pack_basis`](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/_qssp2027.py) handle the source-axis convention together. For example, the even DS response is packed as the negative of the native $rt$ response. Its weight $-D_+$ cancels that minus sign.

## Numerical checks without a Green function library

The first check uses a nonzero angle so that a misplaced angular phase is detectable. It compares (A6) with (A8), then evaluates (A17) near the axis and compares all nine limits with (A18). The amplitudes are dimensionless test values.

```python
import numpy as np
from scipy.special import jv, jvp

k, theta = 1.7, 0.63
V, W = 1.2 - 0.4j, -0.7 + 0.8j

def kernels(m, x):
    phase = np.exp(1j * m * theta)
    Y = jv(m, x) * phase
    P = (V + 1j * W) * jv(m - 1, x) * phase / 2
    Q = (V - 1j * W) * jv(m + 1, x) * phase / 2
    return Y, P, Q

H = k * (V + 1j * W) * np.exp(2j * theta) / 4
limits = [(-k * V / 2, -k * V / 2, 0), (0, 0, 0), (-H, H, 1j * H)]
for m, limit in enumerate(limits):
    x = 1.3
    Y, P, Q = kernels(m, x)
    Jprime = jvp(m, x) * np.exp(1j * m * theta)
    direct = [V * Jprime + 1j * W * m * Y / x,
              1j * V * m * Y / x - W * Jprime]
    np.testing.assert_allclose(direct, [P - Q, 1j * (P + Q)], atol=1e-13)

    x = 1e-8
    r = x / k
    Y, P, Q = kernels(m, x)
    hoop = -((m - 1) * P + (m + 1) * Q) / r
    radial = -k * V * Y - hoop
    shear = k * W * Y / 2 + 1j * ((m - 1) * P - (m + 1) * Q) / r
    np.testing.assert_allclose([hoop, radial, shear], limit, rtol=0, atol=1e-7)
```

The second check rotates a symmetric NED moment tensor explicitly and compares the result with the four trigonometric weights. It includes the north and east directions as well as an oblique ray. Both examples finish silently if all assertions pass.

```python
import numpy as np

M = np.array([[3., 2., -4.], [2., -1., 5.], [-4., 5., 7.]])
h = (M[0, 0] - M[1, 1]) / 2
for alpha in np.deg2rad([0, 37, 90]):
    c, s = np.cos(alpha), np.sin(alpha)
    L = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    A = L.T @ M @ L
    rotated = [(A[0, 0] - A[1, 1]) / 2, A[0, 1], A[0, 2], -A[1, 2]]
    weights = [
        M[0, 1] * np.sin(2 * alpha) + h * np.cos(2 * alpha),
        M[0, 1] * np.cos(2 * alpha) - h * np.sin(2 * alpha),
        M[0, 2] * c + M[1, 2] * s,
        M[0, 2] * s - M[1, 2] * c,
    ]
    np.testing.assert_allclose(rotated, weights, rtol=0, atol=1e-13)
```
