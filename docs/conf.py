"""Build the documentation without importing numerical modules."""
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent / "api"))
from check_coverage import check_reference

metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
project = "DynCFS"
author = "Jiangcheng Zhou"
copyright = "2026, Jiangcheng Zhou"
release = metadata["version"]
version = release
language = "en"
root_doc = "index"
extensions = ["myst_parser", "sphinx.ext.mathjax", "sphinx.ext.githubpages", "sphinx_design", "sphinx_copybutton"]
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "zh", "README.md", "requirements.txt"]
templates_path = [str(ROOT / "docs" / "_templates")]
html_theme = "sphinx_rtd_theme"
html_title = f"DynCFS {release}"
html_short_title = "DynCFS"
html_baseurl = "https://zhou-jiangcheng.github.io/dyncfs/"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "collapse_navigation": True,
    "sticky_navigation": False,
    "navigation_depth": 4,
    "includehidden": True,
    "titles_only": False,
    "prev_next_buttons_location": "bottom",
    "style_external_links": False,
    # This site serves its own language links at the root and under zh/.
    "language_selector": False,
    "version_selector": False,
}
# Preserve the reader's topic when switching manuals, including offline.
PAGE_PAIRS = {
    name: name for name in (
        "index", "installation", "quickstart", "input-files", "configuration",
        "conventions", "derivation", "appendix-a", "cli", "validation", "references", "development", "genindex", "search",
    )
}
PAGE_PAIRS.update({
    "guides/index": "guides", "cases/wenchuan": "wenchuan", "cases/ludian": "ludian",
    "api/index": "api", "changelog": "changes",
})
for name in ("static", "dynamic", "outputs", "parallel", "plotting", "troubleshooting"):
    PAGE_PAIRS[f"guides/{name}"] = name

html_context = {
    "alternate_pages": {
        **PAGE_PAIRS,
        **{f"api/{name}": "api" for name in (
            "configuration", "dynamic", "inputs", "plotting", "science", "static"
        )},
    },
}
html_show_sourcelink = False
html_last_updated_fmt = None

def setup(app):
    app.connect("builder-inited", lambda app: check_reference(ROOT))
