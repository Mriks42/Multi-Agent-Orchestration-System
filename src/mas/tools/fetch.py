"""Read a source's page, not just its search snippet.

The first live Claude run made the gap plain: search found "Datadog Announces
First Quarter 2025 Financial Results", but its snippet carried no figures, so
the writer -- obeying the provenance rules exactly -- declined to state any Q1
financials and filled the report with caveats. The model was not the
bottleneck; the evidence was. This fetches the most promising pages and keeps
the passages that carry numbers, so research has something real to distil.

Three constraints shaped it:

* **Standard library only.** `urllib` and `html.parser`, so reading pages adds
  no dependency to an image that is also the worker image.
* **It is a request made on behalf of a stranger.** The deployed web app fetches
  URLs that came out of search results. A page that redirects to
  169.254.169.254 or localhost would turn the demo into a proxy into its own
  host, so every address -- including each redirect -- must resolve to a public
  IP or the fetch is refused. (Server-side request forgery.)
* **Failure is ordinary.** Paywalls, timeouts, PDFs, bot walls: any of them
  returns "" and the source keeps its snippet. Reading pages makes a report
  better when it works and changes nothing when it does not.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Protocol
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

# A generic client name: nothing identifying the person running the pipeline.
USER_AGENT = "Mozilla/5.0 (compatible; mas-research/0.1)"
MAX_BYTES = 2_000_000


class FetchTool(Protocol):
    def __call__(self, url: str) -> str: ...


class BlockedURL(ValueError):
    """The URL is not an http(s) address that resolves to the public internet."""


# ------------------------------------------------------------------ the guard


def _public(host: str, resolve=socket.getaddrinfo) -> bool:
    """True only when every address `host` resolves to is publicly routable.

    Every address, not the first: a name resolving to one public and one private
    address is exactly the trick this exists to refuse.
    """
    try:
        infos = resolve(host, None)
    except (socket.gaierror, UnicodeError):
        return False
    addresses = {info[4][0] for info in infos}
    return bool(addresses) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses)


def check_url(url: str, resolve=socket.getaddrinfo) -> None:
    """Raise BlockedURL unless `url` is http(s) and its host is public."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BlockedURL(f"not an http(s) URL: {url[:80]}")
    if not _public(parts.hostname, resolve):
        raise BlockedURL(f"host is not on the public internet: {parts.hostname}")


class _GuardedRedirects(urllib.request.HTTPRedirectHandler):
    """Re-check every redirect target: the first hop is not the only one."""

    def __init__(self, resolve):
        self.resolve = resolve

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.resolve)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# ------------------------------------------------------------------ reading


_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"}
_BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6",
          "section", "article", "table", "td", "th", "blockquote"}


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skipping += 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP and self._skipping:
            self._skipping -= 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Readable text, one block per line, with page furniture dropped."""
    parser = _Text()
    parser.feed(html)
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def fetch_text(url: str, timeout: float = 8.0, resolve=socket.getaddrinfo) -> str:
    """The text of an HTML page, or "" for anything that is not one.

    Raises BlockedURL for a non-public address; every other failure -- network,
    HTTP error, a PDF, a page too large -- is "" so the caller can carry on.
    """
    check_url(url, resolve)
    opener = urllib.request.build_opener(_GuardedRedirects(resolve))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
    try:
        with opener.open(request, timeout=timeout) as response:
            if "html" not in (response.headers.get("Content-Type") or ""):
                return ""
            raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                return ""
            charset = response.headers.get_content_charset() or "utf-8"
    except BlockedURL:
        raise
    except (urllib.error.URLError, OSError, ValueError) as exc:
        log.info("could not read %s: %s", url, exc)
        return ""
    return html_to_text(raw.decode(charset, errors="replace"))


# ------------------------------------------------------------------ keeping what matters


def excerpt(text: str, company: str, period: str, limit: int = 2500) -> str:
    """The passages of a page most likely to carry this report's facts.

    A results release runs to thousands of words, most of it boilerplate and
    safe-harbour language, and every character kept is paid for in the prompt.
    Passages are scored by the figures they carry and by naming the company or
    the period, then the best are kept *in page order*, so a table row is not
    separated from the sentence that introduces it.
    """
    from ..agents.figures import extract_figures  # agents import tools, not the reverse at load

    terms = {w for w in re.findall(r"[a-z0-9]+", f"{company} {period}".lower()) if len(w) > 1}
    passages = [p for p in text.splitlines() if len(p) >= 40]

    def score(passage: str) -> float:
        words = set(re.findall(r"[a-z0-9]+", passage.lower()))
        return len(extract_figures(passage)) * 2 + len(terms & words)

    ranked = sorted(range(len(passages)), key=lambda i: -score(passages[i]))
    kept, used = set(), 0
    for i in ranked:
        if score(passages[i]) <= 0 or used >= limit:
            break
        kept.add(i)
        used += len(passages[i]) + 1
    chosen = "\n".join(passages[i] for i in sorted(kept))
    return chosen[:limit].rstrip()


def worth_fetching(sources, company: str, period: str, limit: int) -> list[int]:
    """Indices of the sources most likely to hold this quarter's numbers.

    Search returns results in query order, not usefulness. The earnings release
    names the company, the period and "results" in its title; a market-sizing
    page names none of them. Ties keep search order.
    """
    company_words = set(re.findall(r"[a-z0-9]+", company.lower()))
    period_words = {w for w in re.findall(r"[a-z0-9]+", period.lower()) if len(w) > 1}
    signal = {"results", "earnings", "revenue", "quarter", "quarterly", "financial", "reports"}

    def score(i: int) -> int:
        s = sources[i]
        title = set(re.findall(r"[a-z0-9]+", s.title.lower()))
        return 3 * bool(company_words & title) + 2 * len(period_words & title) + len(signal & title)

    candidates = [i for i, s in enumerate(sources) if s.url]
    return sorted(candidates, key=lambda i: -score(i))[:limit]


def build_fetch_tool(enabled: bool, timeout: float = 8.0) -> FetchTool | None:
    """A page reader, or None when reading pages is off."""
    if not enabled:
        return None

    def fetch(url: str) -> str:
        try:
            return fetch_text(url, timeout=timeout)
        except BlockedURL as exc:
            log.warning("refused to fetch %s", exc)
            return ""

    return fetch
