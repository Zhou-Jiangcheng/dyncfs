# DynCFS manuals

[English manual](https://zhou-jiangcheng.github.io/dyncfs/) · [中文手册](https://zhou-jiangcheng.github.io/dyncfs/zh/)

From the DynCFS repository root, follow the [installation guide](https://zhou-jiangcheng.github.io/dyncfs/installation.html) and run the [three-receiver example](https://zhou-jiangcheng.github.io/dyncfs/quickstart.html). The [validation record](https://zhou-jiangcheng.github.io/dyncfs/validation.html) gives the expected results.

从 DynCFS 仓库根目录开始，按[安装说明](https://zhou-jiangcheng.github.io/dyncfs/zh/installation.html)配置环境，再运行[三个接收点算例](https://zhou-jiangcheng.github.io/dyncfs/zh/quickstart.html)。可按[结果验证](https://zhou-jiangcheng.github.io/dyncfs/zh/validation.html)核对输出。

## Build both manuals / 构建双语手册

The DynCFS and pygrnwang manuals share the Read the Docs theme, Sphinx Design and
a language switch in the breadcrumbs. Use Python 3.12 in a separate environment.
Build English first so the Chinese API links can use its local `objects.inv`.

DynCFS 与 pygrnwang 使用同一套 Read the Docs 主题、Sphinx Design 首页布局和页首语言切换。
在独立的 Python 3.12 环境中，从仓库根目录依次运行以下命令。中文手册通过英文手册的
`objects.inv` 解析 API 链接，因此请先构建英文版。

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -b html -W --keep-going -d docs/_build/doctrees/en docs docs/_build/html
python -m sphinx -b html -W --keep-going -d docs/_build/doctrees/zh docs/zh docs/_build/html/zh
python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

Once the server starts, open `http://127.0.0.1:8000/` for English or
`http://127.0.0.1:8000/zh/` for Chinese. Press Ctrl+C to stop the server.

启动本地服务器后，在浏览器中打开 `http://127.0.0.1:8000/` 阅读英文手册，
或打开 `http://127.0.0.1:8000/zh/` 阅读中文手册。按 Ctrl+C 停止服务。
