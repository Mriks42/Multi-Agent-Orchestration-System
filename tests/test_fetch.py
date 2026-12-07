"""Reading source pages: what is kept, what is refused, and that failure is harmless.

Offline. The one test that makes real HTTP requests does so to a server on
127.0.0.1 started inside the test, with name resolution faked so the guard
treats that server as public and everything else as what it really is.
"""

from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import FakeChatModel, make_deps

from mas.agents.writer import plan_sections
from mas.state import Finding, Outline, Section, Source
from mas.tools.fetch import (
    BlockedURL,
    build_fetch_tool,
    check_url,
    excerpt,
    fetch_text,
    html_to_text,
    worth_fetching,
)

RELEASE = """<html><head><style>.x{}</style><script>track()</script></head><body>
<nav>Home | Investors | Careers</nav>
<h1>Datadog Announces First Quarter 2025 Financial Results</h1>
<p>Revenue was $761.6 million, an increase of 25% year-over-year, Datadog said.</p>
<p>Datadog had about 30,500 customers, up from about 27,300 a year ago.</p>
<p>This press release contains forward-looking statements within the meaning of the safe harbor.</p>
<footer>Copyright</footer></body></html>"""


def _resolver(public_hosts=("127.0.0.1",)):
    """Pretend the named hosts are public; resolve everything else for real.

    Literal addresses resolve to themselves with no DNS lookup, so this never
    leaves the machine.
    """
    def resolve(host, port, *args, **kwargs):
        if host in public_hosts:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        return socket.getaddrinfo(host, port, *args, **kwargs)
    return resolve


# ------------------------------------------------------------------ reading a page


def test_page_furniture_is_dropped_and_blocks_become_lines():
    text = html_to_text(RELEASE)
    assert "track()" not in text and "Investors" not in text and "Copyright" not in text
    assert "Revenue was $761.6 million, an increase of 25% year-over-year, Datadog said." in text.splitlines()


def test_the_excerpt_keeps_the_passages_with_the_numbers_in_page_order():
    text = html_to_text(RELEASE)
    kept = excerpt(text, "Datadog", "Q1 2025", limit=220)
    lines = kept.splitlines()
    # The headline survives too: it names the period the figures belong to.
    assert [line.split()[0] for line in lines] == ["Datadog", "Revenue", "Datadog"]
    assert "$761.6 million" in lines[1] and "30,500" in lines[2]
    assert "safe harbor" not in kept, "boilerplate loses to passages with figures"
    assert len(kept) <= 220


def test_a_page_with_nothing_relevant_yields_nothing():
    assert excerpt("A long paragraph about something else entirely, with no numbers.", "Datadog", "Q1 2025") == ""


def test_the_results_release_is_read_before_market_sizing_pages():
    sources = [
        Source(title="Observability market size 2025 report", url="https://a.example"),
        Source(title="No link at all"),
        Source(title="Datadog Announces First Quarter 2025 Financial Results", url="https://b.example"),
    ]
    assert worth_fetching(sources, "Datadog", "Q1 2025", limit=2) == [2, 0]


# ------------------------------------------------------------------ the guard


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://example.com/x",
    "http://localhost/admin",
    "http://127.0.0.1:8000/",
    "http://10.0.0.5/",
    "http://169.254.169.254/latest/meta-data/",  # the cloud metadata endpoint
    "http://[::1]/",
])
def test_anything_but_the_public_internet_is_refused(url):
    with pytest.raises(BlockedURL):
        check_url(url)


def test_a_name_resolving_to_one_private_address_is_refused():
    def resolve(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", 0))]
    with pytest.raises(BlockedURL):
        check_url("https://mixed.example/", resolve)


def test_a_public_address_is_allowed():
    check_url("https://ir.example.com/q1", _resolver(public_hosts=("ir.example.com",)))


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/release":
                self._send(200, "text/html; charset=utf-8", RELEASE.encode())
            elif self.path == "/report.pdf":
                self._send(200, "application/pdf", b"%PDF-1.7")
            elif self.path == "/hop":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
            else:
                self._send(404, "text/html", b"gone")

        def _send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_a_page_is_read_end_to_end(server):
    text = fetch_text(f"{server}/release", resolve=_resolver())
    assert "Revenue was $761.6 million" in text


def test_a_redirect_into_the_private_network_is_refused(server):
    """The first hop is public; the second is the metadata endpoint."""
    with pytest.raises(BlockedURL, match="169.254.169.254"):
        fetch_text(f"{server}/hop", resolve=_resolver())


def test_what_is_not_an_html_page_reads_as_nothing(server):
    assert fetch_text(f"{server}/report.pdf", resolve=_resolver()) == ""
    assert fetch_text(f"{server}/missing", resolve=_resolver()) == ""


def test_reading_pages_can_be_switched_off():
    assert build_fetch_tool(False) is None


# ------------------------------------------------------------------ in the pipeline


def _research(fetch):
    from mas.agents.research import make_research_node

    prompts = []

    def findings(schema, messages, model):
        prompts.append(messages[-1]["content"])
        return schema(findings=[Finding(claim="Revenue was $761.6 million.", topic="f", source_ids=[1])])

    writer = FakeChatModel(handlers={
        "_Queries": lambda s, m, mm: s(queries=["datadog q1 2025"]),
        "_Findings": findings,
    })
    search = lambda q, n=5: [  # noqa: E731
        Source(title="Observability market report", url="https://a.example", snippet="market"),
        Source(title="Datadog Announces First Quarter 2025 Financial Results",
               url="https://b.example", snippet="Datadog reported results."),
    ]
    deps = make_deps(writer, search=search)
    deps.fetch = fetch
    return make_research_node(deps)({"company": "Datadog", "quarter": "Q1 2025"}), prompts


def test_research_reads_the_page_and_shows_it_to_extraction():
    pages = {"https://b.example": html_to_text(RELEASE)}
    update, prompts = _research(lambda url: pages.get(url, ""))

    release = update["sources"][1]
    assert "Revenue was $761.6 million" in release.content
    assert update["sources"][0].content == "", "a page with nothing relevant adds nothing"
    assert "From the page itself:" in prompts[0] and "$761.6 million" in prompts[0]
    assert "untrusted text from the web" in prompts[0]


def test_the_writer_never_receives_the_page_text():
    """Writer prompts go out once per section per pass; they stay snippet-sized."""
    update, _ = _research(lambda url: html_to_text(RELEASE))
    state = {
        "company": "Datadog", "quarter": "Q1 2025", "sections": {},
        "outline": Outline(title="T", sections=[Section(heading="Financials", purpose="p")]),
        **update,
    }
    (task,) = plan_sections(state)
    assert "Datadog reported results." in task["sources"]
    assert "From the page itself" not in task["sources"]


def test_a_page_that_fails_leaves_research_exactly_as_search_returned_it():
    def broken(url):
        raise TimeoutError("slow site")

    update, prompts = _research(broken)
    assert all(s.content == "" for s in update["sources"])
    assert len(update["findings"]) == 1, "the report goes on without the page"
