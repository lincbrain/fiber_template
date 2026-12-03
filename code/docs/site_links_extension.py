"""The Markdown extension through which Zensical applies site_links.py to every page (mkdocs.yml, `markdown_extensions`).
Zensical imports it by name, so code/docs must be on PYTHONPATH.
"""
from markdown import Extension
from markdown.preprocessors import Preprocessor
from zensical.extensions.context import ContextPreprocessor

from site_links import rewrite


class SiteLinks(Preprocessor):
    def run(self, lines):
        page = ContextPreprocessor.from_markdown(self.md).page
        return rewrite("\n".join(lines), page.path).split("\n")


class SiteLinksExtension(Extension):
    def extendMarkdown(self, md):
        md.preprocessors.register(SiteLinks(md), "site_links", 40)


def makeExtension(**kwargs):
    return SiteLinksExtension(**kwargs)
