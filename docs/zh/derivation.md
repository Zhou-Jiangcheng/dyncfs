# 库仑破裂应力变化的数学推导

如何把六分量应力时程换算成有正负号的库仑破裂应力变化？下面先固定接收断层的几何与滑动方向，再依次放开滑动方向和断层面。带编号的公式对应 [Zhou、Wang 和 Zhang（2026）DynCFS 论文](https://doi.org/10.1093/gji/ggaf534)正文。补充的推导步骤和 Python 算例采用 [DynCFS 的坐标与单位约定](conventions.md)。

[附录 A](appendix-a.md) 从柱谐展开推导下文使用的六分量应力响应，并说明如何在零震中距处取极限。

## 从有限断层到应力张量

在同一接收点、同一时刻，线弹性模型允许将各子断层产生的应力张量相加。第 $j$ 个子断层的剪切模量、面积与滑移量分别为 $G_j,A_j,D_j$，标量地震矩为 $M_{0j}=G_j A_j D_j$。静态计算按子断层几何和滑移量合成位错响应。动态计算中，以 $\mathbf K_j(t)$ 表示按该子断层机制合成并旋转到接收点方位的单位地震矩六分量应力响应。

对位于格林函数库网格单元内的点，令 $q$ 依次表示震源深度、接收深度和震中距。在每个坐标轴上取 $u_q=(q-q_0)/(q_1-q_0)$ 和 $w_q=(1-u_q,u_q)$。沿三个方向依次做线性插值，得到

$$
\mathbf K_j(t)=\sum_{a,b,c=0}^{1}
 w_{z_s,a}w_{z_r,b}w_{R,c}\,\mathbf K_{j,abc}(t).
$$

每一对权重之和为 1，因此八个权重之和也为 1。恰好落在网格节点时只用该节点。若有可用的 P 波前时窗，`_interpolated_stress` 会在加权前扣除各分量的窗内均值。波动方程与格林函数的推导见 [QSEIS2027](https://zhou-jiangcheng.github.io/pygrnwang/zh/qseis2027-derivation.html) 和 [QSSP2027](https://zhou-jiangcheng.github.io/pygrnwang/zh/qssp2027-derivation.html)。

将震源时间函数 $s_j$ 重采样到输出时间间隔 $\Delta t$，用起始零值保留破裂延迟。将矩率的离散积分归一到 $M_{0j}$，再逐分量卷积。可选校正前，地震引起的应力扰动为

$$
\dot M_j[k]=\frac{M_{0j}s_j[k]}{\Delta t\sum_m s_j[m]},
\qquad
\Delta\boldsymbol\sigma_e[i]=\Delta t
\sum_j\sum_{k=0}^{i}\mathbf K_j[i-k]\,\dot M_j[k].
$$

`synthesize_dynamic_stress` 跳过地震矩为零或震源时间函数积分为零的子断层。静态和动态计算共用下述投影公式。若接收面随时间变化，必须**先叠加应力张量，再求最优面**。逐个子断层优化可能各自选出不同的平面。

## 摩擦与孔隙压力

约定拉应力为正，法向应力增大表示断层解夹持。沿用论文的符号，取 Biot 系数为 1，有效法向项为 $\sigma_n-p$。固定断层面和滑动方向，保持摩擦系数 $\mu$ 不变，将 $\tau+\mu(\sigma_n-p)$ 的末值减去初值，得到

$$
\Delta\mathrm{CFS}=\Delta\tau+\mu(\Delta\sigma_n-\Delta p).
\tag{1}
$$

对不排水的各向同性介质，论文用 Skempton 系数 $B$ 和平均应力扰动计算孔隙压力变化

$$
\Delta\sigma_m=\tfrac13\operatorname{tr}(\Delta\boldsymbol\sigma_e),
\qquad \Delta p=B\,\Delta\sigma_m .
$$

若另假定 $\Delta p=c\,\Delta\sigma_n$ 且 $c$ 为常数，将式 (1) 中的 $\Delta\sigma_n$ 提出，定义表观摩擦系数 $\mu'=\mu(1-c)$，得到

$$
\Delta\mathrm{CFS}=\Delta\tau+\mu'\Delta\sigma_n .
\tag{2}
$$

在 $\Delta\sigma_m=\Delta\sigma_n$ 的假设下可进一步写成 $\mu'=\mu(1-B)$。一般情况下，法向应力变化为零时张量的迹仍可能非零，此时应使用式 (1)。显式计算孔压时给出 `mu_f` 和非零的 `B_pore`。采用式 (2) 时，将 $\mu'$ 传给 `mu_f` 并设 `B_pore=0`，以免重复计入孔压效应。

## 固定接收断层上的牵引投影

对 `optimal_type=0`，走向 $\alpha$ 从正北顺时针量起，倾角为 $\delta$，滑动角为 $\lambda$。DynCFS 输入角度单位为度。在北、东、下（NED）坐标中，沿走向、沿上倾方向的单位向量 $\mathbf u,\mathbf v$ 和朝上的单位法向量 $\mathbf n$ 分别为

$$
\begin{aligned}
\mathbf u&=(\cos\alpha,\sin\alpha,0)^T,\\
\mathbf v&=(\cos\delta\sin\alpha,-\cos\delta\cos\alpha,-\sin\delta)^T,\\
\mathbf n&=\mathbf u\times\mathbf v
=(-\sin\delta\sin\alpha,\sin\delta\cos\alpha,-\cos\delta)^T .
\end{aligned}
$$

滑动向量 $\mathbf d=\mathbf u\cos\lambda+\mathbf v\sin\lambda$ 的长度为 1，且 $\mathbf d^T\mathbf n=0$。由柯西牵引公式求单位面积上的力变化，再分别向 $\mathbf n$ 和 $\mathbf d$ 投影，得到式 (1) 中的两个应力分量。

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

只反转 $\mathbf d$ 会改变 $\Delta\tau$ 的符号，同时反转两个向量则式 (4.1) 和 (4.2) 都不变。这解释了 `plane2nd` 的定向约定。若将式 (4.2) 换成切向牵引的模，就无法区分沿指定滑动方向的加载与卸载。

## QSSP 球谐截断对固定接收断层的影响

在相同网格上比较两组 [QSSP2027 截断设置](configuration.md)，用 $\delta$ 表示两次计算之差。将子断层 $j$ 在节点 $b$ 处完成旋转和基线校正的单位地震矩响应写成对称矩阵 $\mathbf K_{jb}$。两次计算使用相同矩率和非负插值权重 $w_{jb}$。将两组卷积相减，再用三角不等式，可得尾段处理或零频校正前的应力差及其上界。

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

这里 $\|\cdot\|_F$ 是完整张量的 Frobenius 范数，因此求平方时，三个非对角分量各计两次。当震源时间函数非负时，括号内的矩率绝对值积分等于 $M_{0j}$。对于给定滑动角的固定接收断层，根据应力对称性，可将式 (1)、(4.1) 和 (4.2) 合并为一次张量双点积。

$$
\begin{aligned}
\mathbf P&=\tfrac12(\mathbf d\mathbf n^T+\mathbf n\mathbf d^T)
  +\mu\left(\mathbf n\mathbf n^T-\tfrac B3\mathbf I\right),\\
\delta\Delta\mathrm{CFS}[i]&=\mathbf P:\delta\Delta\boldsymbol\sigma_e[i].
\end{aligned}
$$

因为 $\mathbf d^T\mathbf n=0$，剪切项与法向及孔压项正交。又因 $\|\mathbf n\mathbf n^T\|_F^2=1$、$\|\mathbf I\|_F^2=3$，这两项的范数平方分别为 $1/2$ 和 $\mu^2(1-2B/3+B^2/3)$。由柯西–施瓦茨不等式可得

$$
|\delta\Delta\mathrm{CFS}[i]|
\le \sqrt{\tfrac12+\mu^2(1-2B/3+B^2/3)}
\,\|\delta\Delta\boldsymbol\sigma_e[i]\|_F .
$$

该式约束的是两次计算之间的**绝对差异**，单位为 Pa。不同子断层的贡献可能互相抵消，剪应力项与法向应力项也可能几乎抵消。因此，频谱截断容差不能保证 ΔCFS 具有同样的相对精度。若在每次计算中重新确定最优方向，请分别核对最终时程和所选方向。

同深度且震中距为零时，点源响应存在奇异性。如果该节点 $b_0$ 的插值权重 $w_{jb_0}>0$，第一个上界中就会出现 $w_{jb_0}\max_i\|\delta\mathbf K_{jb_0}[i]\|_F$。即使实际接收点远离点源，该项也可能对截断位置敏感。比较两次有限截断仍能量化 ΔCFS 的变化，但不能证明点源处存在有限的应力值。

## 用总应力确定滑动方向

对每个候选面，定义其库仑破裂应力以及接收点处的总应力张量

$$
\mathrm{CFS}=\tau+\mu(\sigma_n-p),
\tag{5}
$$

$$
\boldsymbol\sigma(t)=\boldsymbol\sigma_t+\Delta\boldsymbol\sigma_e(t).
\tag{6}
$$

其中 $\boldsymbol\sigma_t$ 为背景构造应力。将式 (6) 代入式 (5) 选择最易破裂的方向。计算变化量时，初态和末态都投影到刚选出的同一方向。因此输出 $\Delta\mathrm{CFS}$ 时，式 (3)–(4.2) 中**只代入地震应力扰动**。若初态和末态各自取最大值，两次选出的断层面可能不同。

当 `optimal_type=1` 时，法向量已知。记 $\mathbf t=\boldsymbol\sigma\mathbf n$。法向牵引与任一面内滑动方向正交，利用柯西–施瓦茨不等式可得

$$
\mathbf t_\parallel=(I-\mathbf n\mathbf n^T)\mathbf t,\qquad
\mathbf d^T\mathbf t=\mathbf d^T\mathbf t_\parallel
\le \|\mathbf t_\parallel\|.
$$

当切向牵引非零时，等号要求 $\mathbf d=\mathbf t_\parallel/\|\mathbf t_\parallel\|$。在走向和上倾向组成的面内基底中，最优滑动角为

$$
\lambda_*=\operatorname{atan2}(\mathbf v^T\mathbf t,\mathbf u^T\mathbf t).
$$

此模式需要完整的构造应力张量。如果总剪应力在舍入误差范围内为零，滑动角没有唯一解。DynCFS 取沿走向的方向，即 $\lambda_*=0^\circ$，再投影地震扰动。

## 为什么两个共轭面都能使 CFS 最大

当 `optimal_type=2` 时，若给定完整构造应力（`tectonic_stress_type=1`），对式 (6) 的实对称张量做特征分解。若只给定主轴（类型 2），直接使用这些方向。将主应力从小到大排列为 $\sigma_1\le\sigma_2\le\sigma_3$，对应正交单位主轴 $\mathbf n_1,\mathbf n_2,\mathbf n_3$。按拉应力为正的约定，$\sigma_1$ 对应最强压缩。记 $w_i=(\mathbf n_i^T\mathbf n)^2$，则 $\sum_i w_i=1$，$\sigma_n=\sum_i w_i\sigma_i$，且

$$
\|\mathbf t_\parallel\|^2
=\mathbf n^T\boldsymbol\sigma^2\mathbf n-\sigma_n^2
=\sum_i w_i\sigma_i^2-\sigma_n^2 .
$$

每个特征值都满足 $(\sigma_i-\sigma_1)(\sigma_3-\sigma_i)\ge0$。两边乘以 $w_i$ 后求和、整理，得到

$$
\|\mathbf t_\parallel\|^2\le
(\sigma_3-\sigma_n)(\sigma_n-\sigma_1)
=r^2-(\sigma_n-\sigma_0)^2 ,
$$

$$
r=\tfrac12(\sigma_3-\sigma_1),\qquad
\sigma_0=\tfrac12(\sigma_3+\sigma_1).
$$

这就是最外层莫尔圆。给定 $\sigma_n$ 时，沿滑动方向的剪应力越大，式 (5) 越大，故最大值在圆周上。若三个特征值互异，取等号要求 $w_2=0$。写出 $\mathbf n=\mathbf n_3\cos\varphi+\mathbf n_1\sin\varphi$，并沿切向量 $\mathbf n_3\sin\varphi-\mathbf n_1\cos\varphi$ 定义有符号剪应力。投影后得到

$$
\tau=(\sigma_3-\sigma_1)\sin\varphi\cos\varphi=r\sin 2\varphi ,
\tag{7.1}
$$

$$
\sigma_n=\sigma_3\cos^2\varphi+\sigma_1\sin^2\varphi
=\sigma_0+r\cos 2\varphi .
\tag{7.2}
$$

在上半圆将式 (7.1)–(7.2) 代入式 (5)。取 $\gamma=\operatorname{atan2}(1,\mu)$，则 $\cos\gamma=\mu/\sqrt{1+\mu^2}$，$\sin\gamma=1/\sqrt{1+\mu^2}$。由余弦差角公式合并剪应力项和摩擦项，得

$$
\mathrm{CFS}=r\sqrt{1+\mu^2}\cos(2\varphi-\gamma)
+\mu(\sigma_0-p).
\tag{8}
$$

当 $2\varphi=\gamma$ 时达到最大值。对下半圆，将法向量关于 $\mathbf n_3$ 镜像并反转对应的剪切正方向，得到另一组解。因此

$$
\varphi_\pm=\pm\theta,\qquad
\theta=\tfrac12\operatorname{atan2}(1,\mu).
\tag{9}
$$

当 $\mu=0$ 时，夹角为 $45^\circ$。与断层方向无关的 $p$ 对所有平面贡献相同的常数。论文指出，即使式 (2) 采用表观摩擦系数 $\mu'$，式 (9) 仍应使用真实摩擦系数 $\mu$。DynCFS 两步共用**同一个** `mu_f`。若两个系数不同，可先用 $\mu$ 确定断层面，再用返回的法向和剪切应力变化以及 $\mu'$ 按式 (2) 计算。

## 将断层法向和滑动方向变换回 NED 坐标

按主应力从大到小的顺序组成正交矩阵 $Q=[\mathbf n_3,\mathbf n_2,\mathbf n_1]$。将两个法向量变换回地理坐标，扣除牵引的法向分量，再将剩下的切向量归一化。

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

当 $\sigma_3>\sigma_1$ 且摩擦系数非负、有限时，代入得 $\mathbf D_\pm=r\sin(2\theta)\,Q(\sin\theta,0,\mp\cos\theta)^T$。前面的正因子在式 (11.2) 中约去，因此程序可以直接使用

$$
\mathbf d_\pm=Q(\sin\theta,0,\mp\cos\theta)^T .
$$

主应力重根对应的特征子空间没有唯一的基。若为静水应力状态，$r=0$，所有面上剪应力都为零，式 (11.2) 无法给出唯一的滑动方向。特征向量的符号选择也可能交换两个共轭面的编号。同一组法向和滑动方向同时反号时，投影结果不变。

`tectonic_stress_type=1` 时，逐采样点用总应力重新求主轴。类型 2 按主应力**从小到大**输入三条正交主轴的方位角和倾伏角。方位角 $a$、向下倾伏角 $h$ 对应向量 $(\cos h\cos a,\cos h\sin a,\sin h)^T$。这些主轴保持固定，DynCFS 反转输入顺序来构造 $Q$。

### 为什么程序只返回一组库仑应力变化

静态和动态最优面程序均返回两组法向和剪切应力变化，单独输出的 $\Delta\mathrm{CFS}$ 由**第二个面**计算。要核对这一结果，记 $W=\mathbf n_3^T\Delta\boldsymbol\sigma_e\mathbf n_1$。分别取正负号展开式 (4.1)–(4.2)，两面相减得

$$
\begin{aligned}
\Delta\sigma_{n,+}-\Delta\sigma_{n,-}&=2W\sin 2\theta,\\
\Delta\tau_+-\Delta\tau_-&=-2W\cos 2\theta .
\end{aligned}
$$

由式 (9) 得 $\cos 2\theta=\mu\sin 2\theta$。当选面与投影使用相同的摩擦系数、孔压与方向无关时，两项在式 (1) 中正好抵消。尽管两面的法向和剪切应力变化可以不同，库仑应力变化在舍入误差范围内相同。如果式 (2) 另用 $\mu'$ 投影，两面的差值变为 $2W(\mu'-\mu)\sin 2\theta$，此时应分别计算。

## 用论文的应力张量做数值核验

式 (12) 是论文验证算例中的静态应力扰动，单位为 Pa。论文使用东、北、上（ENZ）坐标。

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

转为 NED 坐标时，张量的两个指标都要作变换。交换前两个轴并反转第三个轴，迹不变，两个垂向剪应力分量变号。

$$
P=\begin{bmatrix}0&1&0\\1&0&0\\0&0&-1\end{bmatrix},
\qquad
\Delta\boldsymbol\sigma_e^{\mathrm{NED}}
=P\,\Delta\boldsymbol\sigma_e^{\mathrm{ENZ}}P^T .
$$

按 `[NN, NE, ND, EE, ED, DD]` 排列得到 `[-2557, -2029, 1671, 2603, 545, 185]` Pa。为单独检验投影，另选走向为北、倾角为 $90^\circ$、滑动角为零的接收断层。此时法向朝东，滑动方向朝北。取 $\mu=0.8$、$B=0.5$，平均应力变化为 $(2603-2557+185)/3=77$ Pa。由式 (1) 和式 (4.1)–(4.2) 得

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

再用同一扰动检验共轭面。将最小、中间和最大主应力轴依次固定为向下、向东和向北。取 $B=0$，两个面上的法向应力变化相差约 2610 Pa，按相同的摩擦系数计算，两面的 $\Delta\mathrm{CFS}$ 均为 $-2704.54$ Pa。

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

## 比较应力场与应力时程

在同一接收点，用 $C_{\rm uni}$ 和 $C_{\rm lay}$ 分别表示均匀半空间与分层模型的库仑应力变化。论文将绝对差除以两个变化量中绝对值较大者，交换模型顺序不影响结果。

$$
\Delta_R=\frac{|C_{\rm uni}-C_{\rm lay}|}
{\max(|C_{\rm uni}|,|C_{\rm lay}|)} .
\tag{13}
$$

两个变化量同时为零时，该比值无定义。在应力很弱的区域，大的相对差异也可能对应很小的绝对差值，解读时应同时给出应力幅值。

在空间离散检验中，$\sigma_{\rm ref}(t_i)$ 是 25 个子断层解在第 $i$ 个采样点上同一应力分量的算术平均值。对同一分量、接收点和时间窗，论文印刷版给出的表达式为

$$
\mathrm{misfit}=
\frac{\sum_i [\sigma(t_i)-\sigma_{\rm ref}(t_i)]^2}
     {\sum_i [\sigma_{\rm ref}(t_i)]^2}.
\tag{14}
$$

论文正文称其为归一化均方根差。式 (14) 的印刷表达式是平方和之比。若按残差均方根除以非零参考波形的均方根计算，采样点数相消，结果为 $\sqrt{\mathrm{misfit}}$。比较数值时应注明采用哪一种定义。

## 公式与程序的对应关系

| 计算步骤 | 对应公式 | 程序入口 |
| --- | --- | --- |
| 插值并叠加动态应力张量 | 式 (3) 之前 | [`cfs_dynamic.py`](https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/dyncfs/cfs_dynamic.py) · `_interpolated_stress`、`synthesize_dynamic_stress` |
| 固定断层投影与摩擦项 | 式 (1)–(4.2) | [`cfs_static.py`](https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/dyncfs/cfs_static.py) · `cal_cfs_static_single_point_fix_fm`、`cal_coulomb_failure_stress_poroelasticity` |
| 已知断层面上优化滑动角 | 式 (5)、(6)、(11.1)–(11.2) | `cal_cfs_static_single_point_opt_rake`、`cal_cfs_dynamic_single_point_opt_rake` |
| 搜索共轭最优面 | 式 (5)–(11.2) | `cal_cfs_static_single_point_opt_plane`、`cal_cfs_dynamic_single_point_oop` |

输入参数和输出量见[配置说明](configuration.md)、[Python API](api.md) 和[验证方法](validation.md)。
