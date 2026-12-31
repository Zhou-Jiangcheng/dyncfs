# 附录 A　六分量应力的推导

分层介质求解器在水平界面间传递三个位移分量和三个牵引分量。怎样从这六个量得到地下接收点的完整应力张量？牵引直接给出三个应力分量，其余三个由位移的水平导数和本构关系恢复。所得单位地震矩响应就是[库仑应力推导](derivation.md)中的 $\mathbf K_j$。

本节依据 [Zhou、Wang 和 Zhang（2026）的 *DynCFS* 论文](https://doi.org/10.1093/gji/ggaf534)第 14–16 页附录 A 改写，原文采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。式号对应论文中的推导步骤。下文明确区分局地基与固定基，推导辐射系数和轴上极限，并在相关公式旁标明与印刷版的差异。

## 分层介质中的柱谐函数

在水平分层的各向同性固体中，先固定一个频率。取过震源的铅垂线为轴，$z$ 向上，$r$ 沿径向向外，从上方俯视时 $\theta$ 从正东逆时针增加。于是 $(\mathbf e_r,\mathbf e_\theta,\mathbf e_z)$ 构成右手系。读库接口采用从正北顺时针增加的地理方位角 $\alpha$，故 $\theta=\pi/2-\alpha$，相差整周的角度等价。

材料参数仅随深度变化。在水平 Helmholtz 方程 $(\nabla_h^2+k^2)Y=0$ 中令 $Y=R(r)A(\theta)$。方位方向的周期性要求 $A=e^{im\theta}$，其中 $m$ 为整数。令 $x=kr$，径向方程化为贝塞尔方程。取轴上正则的第一类贝塞尔函数 $J_m$ 作为变换基，得到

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

以下撇号表示对整个自变量 $x$ 求导。由链式法则可得

$$
\partial_rY=kJ_m'(x)e^{im\theta},\qquad
\partial_\theta Y=imJ_m(x)e^{im\theta}.
\tag{A3}
$$

对 $k>0$，由铅垂方向、归一化水平梯度及其在水平面内的旋转构造三个矢量柱谐函数。叉乘的次序决定横向项的符号。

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

由式 (A2) 可得 $\nabla_h\cdot\mathbf R=-kY$、$\nabla_h\cdot\mathbf T=0$，以及 $(\nabla\times\mathbf T)_z=kY$。后面将用这三个恒等式消去应变计算中的径向导数。省略系数对频率、深度和波数的依赖，对单个谐波写成

$$
\mathbf f=U_m\mathbf Z+V_m\mathbf R+W_m\mathbf T
=f_z\mathbf e_z+f_r\mathbf e_r+f_\theta\mathbf e_\theta .
\tag{A5}
$$

将式 (A3) 代入式 (A4)，得到局地分量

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

## 相邻贝塞尔阶次与方位相位

将 $J_{m-1}=mJ_m/x+J_m'$ 和 $J_{m+1}=mJ_m/x-J_m'$ 相减、相加，分别得到

$$
J_m'(x)=\tfrac12[J_{m-1}(x)-J_{m+1}(x)],
\tag{A7.1}
$$

$$
\frac{m}{x}J_m(x)=\tfrac12[J_{m-1}(x)+J_{m+1}(x)] .
\tag{A7.2}
$$

式 (A7.2) 采用这一写法可避免轴对称项除以 $m=0$。对任意一对振幅 $a,b$，将相邻两阶分别记为

$$
P(a,b)=\tfrac12(a+ib)J_{m-1}(x)e^{im\theta},\qquad
Q(a,b)=\tfrac12(a-ib)J_{m+1}(x)e^{im\theta}.
$$

定义 $\mathcal R(a,b)=P(a,b)-Q(a,b)$ 和 $\mathcal T(a,b)=i[P(a,b)+Q(a,b)]$。将式 (A6) 按阶次合并，得到

$$
f_z=U_mY,\quad f_r=\mathcal R(V_m,W_m),\quad
f_\theta=\mathcal T(V_m,W_m).
\tag{A8}
$$

**相位因子怎样确定？** 在随方位转动的柱坐标基中，两项都保留 $e^{im\theta}$。在固定的东、北坐标中，$\mathbf e_r=(\cos\theta,\sin\theta)$，$\mathbf e_\theta=(-\sin\theta,\cos\theta)$，故

$$
\begin{aligned}
f_E-if_N&=e^{-i\theta}(f_r-if_\theta)=2e^{-i\theta}P,\\
f_E+if_N&=e^{ i\theta}(f_r+if_\theta)=-2e^{ i\theta}Q.
\end{aligned}
$$

因此印刷版式 (A8) 和 (A11) 中的 $e^{i(m-1)\theta}$、$e^{i(m+1)\theta}$ 对应固定水平坐标分量。若把带有这些相位的量当作局地分量再旋转一次，就会重复旋转。下文式 (A8)、(A11) 和 (A17) 均沿用式 (A4)–(A6) 定义的局地分量。

## 从六维状态到界面牵引

在没有震源的固体焊接界面上，取同一个法向量，位移 $\mathbf u$ 和牵引 $\mathbf t_z=\boldsymbol\sigma\mathbf e_z$ 连续，面内应力则允许跳变。两组向量采用相同的基展开，逆 Hankel 变换的积分测度为 $k\,dk$。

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

将每个位移系数和相应的牵引系数配对。前四项构成 P–SV 系统，后两项构成 SH 系统。

$$
\mathbf y_m=(U_m,E_m,V_m,F_m,W_m,G_m)^T .
\tag{A10}
$$

在接收点两次使用式 (A8)，得到式 (A9) 求和、积分前的被积项。下文用帽号表示单个 $(k,m)$ 的贡献。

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

上式适用于分层半空间的柱谐展开。沿深度的传播过程见 [QSEIS2027 推导](https://zhou-jiangcheng.github.io/pygrnwang/zh/qseis2027-derivation.html)。[QSSP2027](https://zhou-jiangcheng.github.io/pygrnwang/zh/qssp2027-derivation.html) 在球对称地球中用球谐函数求解传播问题。两个后端都提供断层投影所需的物理应力分量。

## 从四类基本源到任意矩张量

震源矩张量 $M$ 为对称张量，以北、东、下（NED）为坐标轴。记相应的单位向量为 $\mathbf e_1,\mathbf e_2,\mathbf e_3$。对 $i\ne j$，定义 $D_{ij}=\mathbf e_i\mathbf e_j^T+\mathbf e_j\mathbf e_i^T$。单位非对角分量在对称位置各取 1。四个参考矩张量分别为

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

各向同性源和竖直 CLVD 源在水平旋转下不变（$m=0$）。两个垂向剪切分量像水平向量一样变换（$|m|=1$）。水平无迹部分按两倍转角变换（$|m|=2$）。这些阶次描述的是**震源辐射方向图**。取水平分量时还会出现式 (A8) 中相邻阶次的贝塞尔函数。

再引入两个旋转方向 $M_{\rm ds2}=D_{23}$ 和 $M_{\rm ss2}=\operatorname{diag}(1,-1,0)$，就能张成对称张量的六维空间。写成 $M=\sum_j A_jM_j$ 后，先取迹求各向同性系数，再由 $M_{33}$ 扣除该系数求 CLVD 系数。其余四个系数由水平对角差和非对角项直接得到。为便于代入式 (A13)，先写出式 (A14)。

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

### 将矩张量转到震源与接收点所在的竖直平面

在 NED 坐标中，取沿震中距方向的单位向量 $\mathbf a$ 和指向其右侧的水平单位向量 $\mathbf b$。这里 $\mathbf b=-\mathbf e_\theta$，向下的单位向量为 $-\mathbf e_z$。令 $c=\cos\alpha$、$s=\sin\alpha$，则

$$
\mathbf a=(c,s,0)^T,\quad \mathbf b=(-s,c,0)^T,\quad
L=[\mathbf a,\mathbf b,\mathbf e_3],\quad M'=L^TML .
$$

直接相乘得 $M'_{13}=cM_{13}+sM_{23}$、$M'_{23}=-sM_{13}+cM_{23}$。对水平子矩阵，利用 $c^2-s^2=\cos 2\alpha$ 和 $2cs=\sin 2\alpha$，即可得到 QSEIS 基下的四个方位权重

$$
\begin{aligned}
S_+&=(M'_{11}-M'_{22})/2\\
   &=A_{\rm ss1}\sin 2\alpha+A_{\rm ss2}\cos 2\alpha,\\
S_-&=M'_{12}=A_{\rm ss1}\cos 2\alpha-A_{\rm ss2}\sin 2\alpha,\\
D_+&=M'_{13}=A_{\rm ds1}\cos\alpha+A_{\rm ds2}\sin\alpha,\\
D_-&=-M'_{23}=A_{\rm ds1}\sin\alpha-A_{\rm ds2}\cos\alpha .
\end{aligned}
$$

关于震源与接收点所在的竖直平面反射时，横向反号。应力分量的两个指标中，横向指标出现零次或两次时为偶分量，出现一次时为奇分量。以下每个 $G$ 均指在给定源深、接收深度、距离和时刻，针对**当前输出分量**归一化的格林响应。奇、偶分量使用各自的记录。线性叠加得到

$$
f_+=A_{\rm exp}G_{\rm exp}^{+}+A_{\rm clvd}G_{\rm clvd}^{+}
      +S_+G_{\rm ss}^{+}+D_+G_{\rm ds}^{+},
\tag{A13.1}
$$

$$
f_-=S_-G_{\rm ss}^{-}+D_-G_{\rm ds}^{-}.
\tag{A13.2}
$$

论文将这两组通道标为 P–SV 和 SH。这里用 $+$、$-$ 表示接收点分量在反射下的奇偶性。由式 (A6) 可见，径向分量本身可以同时包含 $V_m$ 和 $W_m$ 两项。

**方位角核验。** 印刷版式 (A13.1) 的倾滑项为 $A_{\rm ds1}\sin\theta+A_{\rm ds2}\cos\theta$。当 $\theta$ 从正东量起时，该项与 $D_+$ 一致。其余权重也必须使用一致的角度定义。上面四个权重统一使用 `az_deg` 所表示的从正北顺时针增加的 $\alpha$。当 $\alpha=0$ 时，单位 $M_{ND}$ 和单位 $M_{ED}$ 分别给出 $(D_+,D_-)=(1,0)$ 和 $(0,-1)$。到 $90^\circ$ 时，两组分别变为 $(0,1)$ 和 $(1,0)$。

### 需要多少条独立记录？

给定震源深度、接收深度和震中距后，每个偶分量使用四个源权重，每个奇分量使用两个。若某个物理量有 $n_+$ 个偶分量和 $n_-$ 个奇分量，独立记录数为 $4n_++2n_-$。下表使用局地柱坐标轴 $r,\theta,z$。

| 物理量 | 偶分量 | 奇分量 | 独立记录数 |
| --- | --- | --- | --- |
| 位移 | $u_z,u_r$ | $u_\theta$ | $2\times4+2=10$ |
| 水平面上的牵引 | $\sigma_{zz},\sigma_{zr}$ | $\sigma_{z\theta}$ | $2\times4+2=10$ |
| 完整应力 | $\sigma_{zz},\sigma_{zr},\sigma_{rr},\sigma_{\theta\theta}$ | $\sigma_{z\theta},\sigma_{r\theta}$ | $4\times4+2\times2=20$ |

完整应力张量已包含三个牵引分量。位移的 10 条记录不能直接充当六分量应力库。仅知道某一距离处的位移值，无法确定该处位移的空间导数。

## 恢复三个面内应力分量

对固体中的接收点，取位移梯度的对称部分。由于 $\partial_\theta\mathbf e_r=\mathbf e_\theta$、$\partial_\theta\mathbf e_\theta=-\mathbf e_r$，对基向量求导会产生两个曲率项。这里的剪应变采用张量分量。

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

取接收点所在层一侧的拉梅参数 $\lambda,\mu$。这里的 $\mu$ 是剪切模量，单位为 Pa。[断层投影](derivation.md)中的摩擦系数为无量纲量。记体积应变为 $\Theta=\operatorname{tr}\boldsymbol\varepsilon$，各向同性本构关系为

$$
\sigma_{ij}=\lambda\delta_{ij}\Theta+2\mu\varepsilon_{ij}.
\tag{A16}
$$

### 非零震中距

当 $r>0$ 时，简记 $P=P(V_m,W_m)$、$Q=Q(V_m,W_m)$。在式 (A15) 中代入 $\widehat u_r=P-Q$、$\widehat u_\theta=i(P+Q)$ 和 $\partial_\theta\to im$。环向应变的分子为 $P-Q-m(P+Q)$，于是

$$
\widehat\varepsilon_{\theta\theta}
=-\frac{(m-1)P+(m+1)Q}{r}.
\tag{A17.1}
$$

两个水平正应变之和等于水平散度。由于 $\mathbf T$ 无散，只有 $\mathbf R$ 对水平散度有贡献，因而

$$
\widehat\varepsilon_{rr}
=-kV_mY-\widehat\varepsilon_{\theta\theta}.
\tag{A17.2}
$$

对剪应变，引入绕铅垂轴的微小旋转 $\omega_z=(\nabla\times\mathbf u)_z/2$。从式 (A15) 的剪应变中减去该旋转的柱坐标表达式，$u_\theta$ 的径向导数相消，得到

$$
\varepsilon_{r\theta}-\omega_z
=(\partial_\theta u_r-u_\theta)/r,\qquad
\widehat\omega_z=kW_mY/2 .
$$

代入位移，得到最后一个水平应变分量

$$
\widehat\varepsilon_{r\theta}
=\frac{kW_mY}{2}+\frac{i}{r}[(m-1)P-(m+1)Q].
\tag{A17.3}
$$

### 消去铅垂导数

式 (A11) 给出法向牵引 $\widehat\sigma_{zz}=E_mY$。利用 $\widehat\Theta=\widehat\varepsilon_{zz}-kV_mY$，由式 (A16) 可得

$$
E_mY=(\lambda+2\mu)\widehat\varepsilon_{zz}-\lambda kV_mY,
\qquad
\widehat\Theta=\frac{E_m-2\mu kV_m}{\lambda+2\mu}Y .
$$

将上式与式 (A17) 联立，就可以补齐应力张量，无需对离散接收深度上的波形作差分。

$$
\begin{aligned}
\widehat\sigma_{rr}&=\lambda\widehat\Theta+2\mu\widehat\varepsilon_{rr},\\
\widehat\sigma_{\theta\theta}&=\lambda\widehat\Theta+2\mu\widehat\varepsilon_{\theta\theta},\\
\widehat\sigma_{r\theta}&=2\mu\widehat\varepsilon_{r\theta}.
\end{aligned}
$$

对每个 $(k,m)$ 均可用 $\operatorname{tr}\widehat{\boldsymbol\sigma}=(3\lambda+2\mu)\widehat\Theta$ 核验。对六个分量分别完成式 (A9) 的求和、积分和频率逆变换，即得应力时程。

## 零震中距处的极限

取震源和接收点深度不同的情形，令 $r\to0$，从而排除点源自身的奇点。轴上柱坐标基的方位没有唯一定义，因此先固定趋近方位 $\theta$，最后再旋转到固定坐标。对 $x=kr\to0$，有

$$
\begin{aligned}
J_0(x)&=1+O(x^2),\qquad J_{-1}(x)=-J_1(x),\\
J_1(x)&=x/2+O(x^3),\qquad J_2(x)=x^2/8+O(x^4),\\
J_3(x)&=x^3/48+O(x^5).
\end{aligned}
$$

下列帽号表示式 (A17) 中相应频谱项的极限。对实正弦、余弦基，只需考虑三个非负的震源阶次。复指数展开中的负阶项由 $J_{-m}=(-1)^mJ_m$ 及相应负阶振幅求出。

### 轴对称源，$m=0$

此时 $P/r\to-k(V_0+iW_0)/4$，$Q/r\to k(V_0-iW_0)/4$。第一项的负号来自 $J_{-1}$。式 (A17.1) 化为 $(P-Q)/r$。在式 (A17.3) 中，$-i(P+Q)/r$ 恰好抵消 $kW_0/2$。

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

### 倾滑源阶次，$m=1$

可能发散的 $J_0/r$ 在取极限前已经乘以 $m-1=0$。$J_2/r$ 和 $J_1$ 均随 $r$ 线性趋零。此时三个**水平应变**都为零，水平位移仍可为有限非零值。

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

### 走滑源阶次，$m=2$

此时 $Q/r\to0$、$J_2\to0$，而 $P/r\to H$，其中 $H=k(V_2+iW_2)e^{2i\theta}/4$。因此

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

**与印刷版的极限核对。** 这里的式 (A18.1)–(A18.3) 使用 $J_{-1}=-J_1$ 和式 (A6) 中共同的局地相位。轴对称源在轴上给出相等的两个水平正应变，水平剪应变为零。对 $m=2$，局地相位为 $e^{2i\theta}$，而印刷版式 (A18.7)、(A18.9) 中为 $e^{i\theta}$。令 $C$ 表示从 $(r,\theta)$ 到 $(E,N)$ 的水平旋转矩阵，在固定坐标中可作如下检验

$$
C\begin{bmatrix}H&iH\\ iH&-H\end{bmatrix}C^T
=\frac{k(V_2+iW_2)}{4}
\begin{bmatrix}1&i\\i&-1\end{bmatrix},
\qquad
C=\begin{bmatrix}\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta\end{bmatrix}.
$$

趋近方位在旋转后完全消去。接收点位于震源正上方或正下方时，可用这一性质检验程序。

## 从局地应力张量到 DynCFS

将六个分量按局地坐标 $(r,\theta,z)$ 组装成对称张量。先对两个指标同时旋转，得到东、北、上（ENU）坐标的应力，再交换两个水平轴并反转竖直轴，得到 NED 应力。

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

$B$ 的列向量是用 ENU 表示的局地单位向量。在 $\alpha=0$ 时，三列分别指向北、西、上。QSEIS 原生分量在该方位指向北、东、下，所以原生张量先对两个指标施加 $\operatorname{diag}(1,-1,-1)$ 的符号变换，再使用 $B$。若读库接口已经返回旋转后的 ENU 应力，只需进行第二步变换。

若使用六分量数组，第二步等价于

$$
[NN,NE,ND,EE,ED,DD]=[NN,EN,-NU,EE,-EU,UU].
$$

上式各项均为应力分量，单位 Pa。在 [`cfs_dynamic.py`](https://github.com/Zhou-Jiangcheng/dyncfs/blob/main/dyncfs/cfs_dynamic.py) 中，`_interpolated_stress` 对相邻节点的 ENU 响应插值。`synthesize_dynamic_stress` 对各子断层的贡献卷积、叠加，并将合成的时程转成 NED。[正文推导](derivation.md)再将 $\Delta\boldsymbol\sigma_e\mathbf n$ 投影到接收断层上。在 ENU 转为 NED 这一步，含一个铅垂指标的剪应力只反号一次。

### 两个读库接口的权重约定

基本源的定义决定各条记录的符号。下表中偶分量对应 EX、SS、DS、CLVD，奇分量对应 SS、DS。每一行的权重都要与对应的格林函数基配套使用。

| 读库接口 | 偶分量权重 | 奇分量权重 |
| --- | --- | --- |
| [QSEIS2027](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_qseis2027.py) | $(A_{\rm exp},S_+,D_+,A_{\rm clvd})$ | $(S_-,D_-)$ |
| [QSSP2027](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_qssp2027.py) · `spgrn` | $(A_{\rm exp},S_+,-D_+,A_{\rm clvd})$ | $(-S_-,D_-)$ |

QSEIS2027 调用[共用的 QSEIS 读库程序](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_qseis2025.py)合成各分量。QSSP2027 紧凑应力库由 [`_spgrn_weights`](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/read_spgrn2020.py) 和 [`pack_basis`](https://github.com/Zhou-Jiangcheng/pygrnwang/blob/main/pygrnwang/_qssp2027.py) 共同处理源坐标约定。例如偶分量 DS 记录在打包时取原生 $rt$ 响应的负值，其权重 $-D_+$ 恰好抵消这一负号。

## 无需建库的数值核验

第一项检验特意取非零方位角，以便识别相位因子错误。先比较式 (A6) 与 (A8)，再在轴附近计算式 (A17)，核对式 (A18) 的九个极限。振幅为无量纲测试值。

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

第二项检验对一个 NED 对称矩张量直接作矩阵旋转，将结果与四个三角函数权重逐项比较。除正北和正东外，还选取一个斜向方位。两段代码的断言全部通过时均无输出。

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
