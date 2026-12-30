# 计算指南

先按[快速入门](quickstart.md)检查环境，再根据目标选择计算流程。除非另有说明，下列示例从 DynCFS 仓库根目录运行。命令行和 Python 接口采用相同的[输入格式](input-files.md)及[应力约定](conventions.md)。

| 目标 | 需要核对的内容 |
|---|---|
| [计算静态应力](static.md) | 每个接收点的应力张量、法向应力和剪应力 |
| [合成动态应力](dynamic.md) | 三个接收点的时程、采样间隔和张量分量 |
| [读取输出](outputs.md) | 接收点、分量、时刻与文件行列的对应关系 |
| [并行计算与复用](parallel.md) | 进程数、格林函数库和逐点缓存的适用范围 |
| [绘制结果](plotting.md) | 断层和地图的方向、时间标签与色标单位 |
| [排查问题](troubleshooting.md) | 输入路径、求解器日志和缺失或异常的输出 |

```{toctree}
:maxdepth: 1

static
dynamic
outputs
parallel
plotting
troubleshooting
```
