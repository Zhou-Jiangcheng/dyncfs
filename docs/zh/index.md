# DynCFS 中文手册 ({sub-ref}`release`)

```{figure} ../_static/dyncfs-logo.png
:alt: DynCFS · 库仑应力正负变化及震后静态偏移
:align: center
:width: 318px
:target: https://github.com/Zhou-Jiangcheng/dyncfs

计算静态和动态库仑破裂应力变化（ΔCFS）
```

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} 入门

- [安装与环境配置](installation.md)
- [三个接收点算例](quickstart.md)
- [输入文件](input-files.md)
- [配置参数](configuration.md)
- [分量、单位与时间](conventions.md)
- [库仑应力的数学推导](derivation.md)
- [附录 A　六分量应力的推导](appendix-a.md)
- [命令行工具](cli.md)
:::

:::{grid-item-card} 使用指南

- [静态应力计算](static.md)
- [动态应力与合成](dynamic.md)
- [输出文件](outputs.md)
- [并行计算](parallel.md)
- [绘图](plotting.md)
- [常见问题](troubleshooting.md)
:::

:::{grid-item-card} 参考资料

- [Python 接口](api.md)
- [结果验证](validation.md)
- [版本变化与旧库](changes.md)
- [检查运行环境](development.md)
- [参考文献](references.md)
- [GitHub 源码](https://github.com/Zhou-Jiangcheng/dyncfs)
:::
::::

[静态计算](static.md)根据子断层面积和滑动量求最终应力变化，可用 EDSTAT2027 在断层面上积分，默认采用 EDGRN2 和 EDCMP2。[动态计算](dynamic.md)使用地震矩和震源时间函数合成应力时程。分层半空间选 **QSEIS2027**，球形地球选 **QSSP2027**。从旧版本升级时，请先在新目录[重建动态格林函数库](changes.md)。

[汶川算例](wenchuan.md)展示如何将应力投影到已知接收断层上。[鲁甸算例](ludian.md)展示如何绘制固定深度上的区域分布图。

```{toctree}
:caption: 入门
:hidden:
:maxdepth: 1

安装与环境配置 <installation>
三个接收点算例 <quickstart>
输入文件 <input-files>
配置参数 <configuration>
科学约定 <conventions>
库仑应力的数学推导 <derivation>
附录 A　六分量应力的推导 <appendix-a>
命令行工具 <cli>
```

```{toctree}
:caption: 使用指南
:hidden:
:maxdepth: 1

计算指南 <guides>
汶川地震 <wenchuan>
鲁甸地震 <ludian>
```

```{toctree}
:caption: 参考资料
:hidden:
:maxdepth: 1

Python 接口 <api>
结果验证 <validation>
版本变化与旧库 <changes>
检查运行环境 <development>
参考文献 <references>
```
