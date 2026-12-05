import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, "tests/unit")
from test_adapters_meituan_tencent import tc_article
from app.crawl.adapters.tencent import render_article_html, _load_next_data, _article_detail
h = tc_article()
loaded = _load_next_data(h)
print("loaded", loaded is not None)
if loaded:
    root, props = loaded
    print("detail", _article_detail(props) is not None)
    print(root.cssselect(".mod-content__markdown .cdc-article-editor__container"))
    print(repr(root.cssselect(".mod-content__markdown")[0].text_content()))
try:
    r = render_article_html(h)
    print("rendered", r is not None)
except Exception as e:
    import traceback; traceback.print_exc()
