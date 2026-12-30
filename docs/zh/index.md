# 有限断层引起的库仑应力变化

```{raw} html
<p class="hero-kicker">DynCFS · 计算地震学</p>
<p class="hero-copy">根据震源断层的滑动分布和破裂过程，计算接收断层或指定深度网格上的法向应力、剪应力和库仑破裂应力变化（ΔCFS）。</p>
```

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 跑通第一个算例
:link: quickstart
:link-type: doc

计算三个接收点的静态和动态应力，用输出文件复核 ΔCFS。
:::

:::{grid-item-card} 准备有限断层模型
:link: input-files
:link-type: doc

确定子断层顺序、几何参数、滑动量、地震矩和震源时间函数的采样间隔。
:::

:::{grid-item-card} 读取应力时程
:link: outputs
:link-type: doc

根据 CSV 文件的行列号定位接收点、应力张量分量和时刻。
:::
::::

## 选择计算方式

- 关注破裂结束后的静态变化时，使用 [EDGRN2 和 EDCMP2](static.md)。应力幅值与子断层面积和滑动量有关。
- 关注波传播引起的应力变化时，使用 [QSEIS2025 或 QSSP2020](dynamic.md)。需要给出地震矩和震源时间函数。比较动静态结果前，先核对[时间起点、应力正负号和单位](conventions.md)。
- 已知接收断层机制时，可以参照[汶川地震算例](wenchuan.md)。要绘制固定深度的区域分布图，可以参照[鲁甸地震算例](ludian.md)。

使用已有格林函数库前，先查看[版本变化与旧库处理](changes.md)，确定是否需要重新建库。

```{toctree}
:maxdepth: 2
:caption: 入门

安装 <installation>
快速入门 <quickstart>
```

```{toctree}
:maxdepth: 2
:caption: 使用指南

配置参数 <configuration>
输入文件 <input-files>
科学约定 <conventions>
计算指南 <guides>
命令行 <cli>
```

```{toctree}
:maxdepth: 2
:caption: 地震算例

汶川地震 <wenchuan>
鲁甸地震 <ludian>
```

```{toctree}
:maxdepth: 2
:caption: 参考

Python 接口 <api>
结果验证 <validation>
版本变化 <changes>
检查安装环境 <development>
参考文献 <references>
```
