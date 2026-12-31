# 坐标、应力与时间约定

从[库仑应力的数学推导](derivation.md)了解如何将地震应力张量投影到指定断层，以及构造应力如何决定最优破裂面。

## 张量分量与单位

DynCFS 采用北、东、下（NED）坐标，六个独立应力分量按以下顺序存储。

```text
[σNN, σNE, σND, σEE, σED, σDD]
```

$$
\boldsymbol{\sigma} =
\begin{bmatrix}
\sigma_{NN} & \sigma_{NE} & \sigma_{ND} \\
\sigma_{NE} & \sigma_{EE} & \sigma_{ED} \\
\sigma_{ND} & \sigma_{ED} & \sigma_{DD}
\end{bmatrix}.
$$

结果数组和 CSV 的应力单位为 **Pa**，除以 $10^6$ 得 MPa。配置文件中的完整构造应力张量用 **MPa**，`read_config` 在读入时将其换算为 Pa。直接调用 Python 应力接口时应传 Pa。

pygrnwang 旋转后的应力采用东、北、上（ENU）顺序 `[EE, EN, EU, NN, NU, UU]`。DynCFS 交换水平轴，并改变竖直剪应力分量的符号。高层动态工作流自动把零频校正用的静态 NED 张量转成 ENU。直接调用合成函数时，传给 `static_stress` 的张量采用 **ENU**。

## 库仑破裂应力变化

以拉应力为正。设单位法向为 $\mathbf n$，单位滑动方向为 $\mathbf d$，则法向应力变化和有符号剪应力变化为

$$
\Delta\sigma_n = \mathbf n^T\Delta\boldsymbol\sigma\mathbf n,
\qquad
\Delta\tau = \mathbf d^T\Delta\boldsymbol\sigma\mathbf n.
$$

当 `B_pore=0` 时，可将 `mu_f` 解释为有效摩擦系数，

$$
\Delta CFS=\Delta\tau+\mu_f\Delta\sigma_n.
$$

当 `B_pore` 非零时，程序加入平均应力项，

$$
\Delta CFS=\Delta\tau+
\mu_f(\Delta\sigma_n-B_{pore}\Delta\sigma_m),
\qquad
\Delta\sigma_m=\mathrm{tr}(\Delta\boldsymbol\sigma)/3.
$$

在给定接收机制下，正值表示失稳倾向增加。可以用一个简单例子核对正负号。若 `mu_f=0.4`、`B_pore=0` 且剪应力不变，拉应力增加 10 kPa 对应 ΔCFS 增加 4 kPa，压应力增加 10 kPa 则对应 ΔCFS 减少 4 kPa。

## 接收机制

| `optimal_type` | 接收面和滑动方向 | 构造应力输入 |
|---|---|---|
| 0 | 固定走向、倾角和滑动角 | 无需提供 |
| 1 | 固定走向和倾角，沿总剪应力方向选取滑动角 | 类型 1，完整张量 |
| 2 | 两组最优共轭面 | 类型 1 完整张量或类型 2 主应力轴方向 |

完整张量模式按构造应力与地震扰动之和确定方向，随后只投影地震引起的应力变化。模式 1 的总剪应力在舍入精度范围内为零时，滑动角无唯一解，程序采用走向方向，即滑动角 0°。

类型 2 输入依次为 `[方位角1, 俯角1, 方位角2, 俯角2, 方位角3, 俯角3]`，单位度。按拉为正的主应力从小到大排列，即最强压缩轴在前。方位角从正北顺时针量起，俯角向下为正。应给出三条相互正交的轴，不需要应力大小。此时方向保持固定，使用完整张量时最优方向可以随时间变化。

模式 2 保存两个面的法向、滑动方向、法向应力和剪应力，最终 ΔCFS 使用第 2 个共轭面。核算[鲁甸算例](ludian.md)时，取 `normal_stress2` 和 `shear_stress2` 对应的文件。

## 震源归一化

静态计算依据面积和滑动量，动态计算将 STF 归一到标量地震矩。保持 $M_0=\mu A D$ 各量一致，剪切模量用 Pa，面积用 m²，滑动量用 m。

STF 和应力的采样间隔分别设置。离散积分等于样值之和乘以采样间隔。STF 开头的零表示破裂延迟，积分为零的 STF 无动态贡献。`cut_stf=k` 为正时保留索引 0 至 k−1，后续样点清零，滑动量和地震矩按保留的积分比例缩放。正的 `slip_thresh` 将低于阈值的滑动量和矩置零，保留原行序。

## 时间轴与基线

记录总时长为 `(sampling_num - 1) * sampling_interval_cfs`。动态 CSV 不含时间列。QSEIS2027 关闭折合时间时，第 k 个样点的时刻为 `k * sampling_interval_cfs`，从索引 0 和发震时刻起算。更改折合时间后应检查时间对齐。

动态合成先根据每个格林函数节点的 P 到时扣除该节点的 P 波前均值，再插值并与 STF 卷积。`max_slowness` 取有限值时，程序还可能对尾段取均值或用静态张量校正零频，详见[动态计算](dynamic.md)。比较峰峰值时，请明确是否包含未扰动的零基准。鲁甸算例对时程 `x` 使用 `max(0, x.max()) - min(0, x.min())`。
