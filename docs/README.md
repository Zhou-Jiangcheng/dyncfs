# DynCFS manuals

[English manual](index.md) · [中文手册](zh/index.md)

From the DynCFS repository root, follow the [installation guide](installation.md) and run the [three-receiver example](quickstart.md). The [validation record](validation.md) gives the expected results.

从 DynCFS 仓库根目录开始，按[安装说明](zh/installation.md)配置环境，再运行[三个接收点算例](zh/quickstart.md)。可按[结果验证](zh/validation.md)核对输出。

## Build both manuals / 构建双语手册

The DynCFS and pygrnwang manuals share the Read the Docs theme, Sphinx Design and
a language switch in the breadcrumbs. Use Python 3.12 in a separate environment.
Build English first so the Chinese API links can use its local `objects.inv`.

DynCFS 与 pygrnwang 使用同一套 Read the Docs 主题、Sphinx Design 首页布局和页首语言切换。
在独立的 Python 3.12 环境中，从仓库根目录依次运行以下命令。中文手册通过英文手册的
`objects.inv` 解析 API 链接，因此请先构建英文版。

```bash
python -m pip install -r docs/requirements.txt
python docs/api/check_coverage.py
python -m sphinx -b html -W --keep-going -d docs/_build/doctrees/en docs docs/_build/html
python -m sphinx -b html -W --keep-going -d docs/_build/doctrees/zh docs/zh docs/_build/html/zh
python docs/check_manuals.py docs/_build/html
python -m http.server 8000 --directory docs/_build/html
```

[English preview](http://localhost:8000/) · [中文预览](http://localhost:8000/zh/)
