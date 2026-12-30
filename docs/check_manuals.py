"""Check local links, API anchors and language switching in the built site."""
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup


def check(site):
    root = site.resolve(strict=True)
    zh = root / "zh"
    dirs = [root, root / "api", root / "cases", root / "guides", zh]
    pages = {
        path: BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for folder in dirs for path in folder.glob("*.html")
    }
    for folder in (root, zh):
        assert folder / "index.html" in pages
        assert folder / "search.html" in pages
        assert (folder / "searchindex.js").stat().st_size > 1000
    assert (root / "searchindex.js").read_bytes() != (zh / "searchindex.js").read_bytes()
    anchors = {p: {tag["id"] for tag in doc.find_all(id=True)} for p, doc in pages.items()}
    problems = set()
    targets = {}
    for page, doc in pages.items():
        name = page.relative_to(root)
        chinese = page.parent == zh
        lang = "zh-CN" if chinese else "en"
        if doc.html.get("lang") != lang:
            problems.add(f"{name} has an unexpected language")
        switch = doc.select_one("nav.manual-languages a[hreflang]")
        if not switch:
            problems.add(f"{name} lacks a language link")
        else:
            target = (page.parent / switch["href"]).resolve()
            targets[page] = target
            if target not in pages or (target.parent == zh) == chinese:
                problems.add(f"{name} switches to the wrong manual")
        for tag in doc.select("a[href], img[src], script[src], link[rel=stylesheet]"):
            href = tag.get("href") or tag.get("src") or ""
            url = urlsplit(href)
            if url.scheme or url.netloc or not href:
                continue
            path = (page.parent / unquote(url.path)).resolve() if url.path else page
            if not path.is_relative_to(root) or not path.is_file():
                problems.add(f"{name} missing {href}")
            elif url.fragment and path in anchors and unquote(url.fragment) not in anchors[path]:
                problems.add(f"{name} broken anchor {href}")
    for path in pages:
        if path.parent == zh and targets.get(targets.get(path)) != path:
            problems.add(f"{path.name} fails the language round trip")
    inventory = Path(__file__).with_name("api") / "public-api.json"
    expected = set(json.loads(inventory.read_text(encoding="utf-8")))
    actual = {urlsplit(a["href"]).fragment for a in pages[zh / "api.html"].select("a[href]")}
    if expected - actual:
        problems.add(f"Missing Chinese API links: {sorted(expected - actual)}")
    if problems:
        raise ValueError("\n".join(sorted(problems)))
    print(f"Checked {len(pages)} HTML pages, {len(expected)} API links and two search indexes.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
