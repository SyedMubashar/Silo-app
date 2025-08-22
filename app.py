import asyncio
import re
import time
import json
from collections import defaultdict, deque, Counter
from dataclasses import dataclass, field
from typing import Dict, Set, List, Tuple, Optional
from urllib.parse import urlsplit, urlunsplit, urljoin, urlparse, urlunparse, parse_qsl, urlencode

import aiohttp
import pandas as pd
import numpy as np
import streamlit as st
import tldextract
import networkx as nx
from bs4 import BeautifulSoup
from pyvis.network import Network
from io import StringIO
from jinja2 import Template

try:
    from playwright.async_api import async_playwright
except Exception:
    async_playwright = None

try:
    import lxml.etree as ET
except Exception:
    ET = None

try:
    import pdfkit
except Exception:
    pdfkit = None

# Embeddings/Clustering
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:
    SentenceTransformer = None
    KMeans = None
    TfidfVectorizer = None

# ---------------------------
# Utilities
# ---------------------------

USER_AGENT = "SiloAuditor/2.0 (+https://local)"

def normalize_url(raw_url: str, strip_query: bool = True, force_https: bool = False, unify_trailing_slash: bool = True) -> str:
    try:
        parts = urlsplit(raw_url)
    except Exception:
        return raw_url

    scheme = parts.scheme.lower() or "https"
    netloc = parts.netloc.lower()
    if force_https:
        scheme = "https"

    path = parts.path or "/"
    path = re.sub(r"/{2,}", "/", path)

    if unify_trailing_slash:
        if "." not in path.split("/")[-1] and not path.endswith("/"):
            path = path + "/"
        if path == "//":
            path = "/"

    query = "" if strip_query else urlencode(sorted(parse_qsl(parts.query)), doseq=True)
    fragment = ""

    return urlunsplit((scheme, netloc, path, query, fragment))


def same_site(url_a: str, url_b: str, include_subdomains: bool = False) -> bool:
    a = tldextract.extract(url_a)
    b = tldextract.extract(url_b)
    if a.suffix != b.suffix or a.domain != b.domain:
        return False
    if include_subdomains:
        return True
    return a.subdomain == b.subdomain


def get_silo_from_path(url: str) -> str:
    p = urlsplit(url).path
    if not p or p == "/":
        return "root"
    segs = [s for s in p.split("/") if s]
    return segs[0] if segs else "root"


def guess_hub_url_for_silo(origin: str, silo: str) -> str:
    base = f"{urlsplit(origin).scheme}://{urlsplit(origin).netloc}"
    if silo == "root":
        return normalize_url(base + "/")
    return normalize_url(base + f"/{silo}/")


def extract_links(html: str, base_url: str) -> List[Tuple[str, bool]]:
    out = []
    soup = BeautifulSoup(html, "lxml")
    for a in soup.find_all("a", href=True):
        href = a.get("href").strip()
        if href.startswith(("javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, href)
        rel = (a.get("rel") or [])
        is_nofollow = any(str(r).lower() == "nofollow" for r in rel)
        out.append((abs_url, is_nofollow))
    return out


def get_text(soup: BeautifulSoup, selector: str) -> Optional[str]:
    el = soup.select_one(selector)
    if el and el.get_text(strip=True):
        return el.get_text(strip=True)
    return None


def detect_meta_robots(soup: BeautifulSoup) -> Tuple[bool, bool]:
    tags = soup.find_all("meta", attrs={"name": re.compile("^robots$", re.I)})
    noindex = False
    nofollow = False
    for t in tags:
        content = (t.get("content") or "").lower()
        if "noindex" in content:
            noindex = True
        if "nofollow" in content:
            nofollow = True
    return noindex, nofollow


def extract_canonical(soup: BeautifulSoup, base_url: str) -> Optional[str]:
    link = soup.find("link", rel=re.compile("canonical", re.I))
    if link and link.get("href"):
        href = urljoin(base_url, link.get("href").strip())
        return href
    return None


def looks_like_asset(url: str) -> bool:
    return bool(re.search(r"\.(png|jpe?g|gif|svg|webp|css|js|pdf|zip|rar|7z|mp4|mp3|avi|mov|woff2?|ttf|eot)(\?|$)", url, re.I))


def is_probably_html(content_type: Optional[str]) -> bool:
    if not content_type:
        return True  # if missing, assume HTML from browsers
    return "text/html" in content_type.lower() or "application/xhtml" in content_type.lower()


def extract_breadcrumbs(soup: BeautifulSoup, base_url: str) -> List[Tuple[str, str]]:
    """
    Returns list of (name, url) from JSON-LD BreadcrumbList
    """
    crumbs = []
    for script in soup.find_all("script", attrs={"type": re.compile("ld\\+json", re.I)}):
        raw = script.string or script.text
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue

        def ensure_list(x):
            if x is None:
                return []
            if isinstance(x, list):
                return x
            return [x]

        objects = []
        if isinstance(data, dict) and "@graph" in data:
            objects = ensure_list(data["@graph"])
        else:
            objects = ensure_list(data)

        for obj in objects:
            if not isinstance(obj, dict):
                continue
            t = obj.get("@type")
            types = [t] if isinstance(t, str) else (t or [])
            if any("BreadcrumbList" in str(tt) for tt in types):
                items = ensure_list(obj.get("itemListElement"))
                for it in items:
                    # item can be dict {'@type':'ListItem','item':{'@id':..., 'name':...}}
                    if not isinstance(it, dict):
                        continue
                    item = it.get("item") or {}
                    if isinstance(item, str):
                        url = urljoin(base_url, item)
                        name = it.get("name") or ""
                    else:
                        url = urljoin(base_url, item.get("@id") or item.get("url") or "")
                        name = item.get("name") or it.get("name") or ""
                    if url:
                        crumbs.append((name.strip(), normalize_url(url)))
    # Deduplicate preserving order
    seen = set()
    out = []
    for name, url in crumbs:
        if url not in seen:
            out.append((name, url))
            seen.add(url)
    return out


@dataclass
class Page:
    url: str
    final_url: str
    status: int
    content_type: Optional[str]
    depth: int
    title: Optional[str] = None
    h1: Optional[str] = None
    canonical: Optional[str] = None
    meta_noindex: bool = False
    meta_nofollow: bool = False
    out_links: List[str] = field(default_factory=list)
    out_links_nofollow: Set[str] = field(default_factory=set)
    in_links: Set[str] = field(default_factory=set)
    silo: str = "root"
    referrers: Set[str] = field(default_factory=set)
    is_redirect: bool = False
    error: Optional[str] = None
    breadcrumbs_urls: List[str] = field(default_factory=list)
    breadcrumbs_text: List[str] = field(default_factory=list)


# ---------------------------
# Crawler
# ---------------------------

class Crawler:
    def __init__(
        self,
        start_url: str,
        max_pages: int = 500,
        max_depth: int = 5,
        concurrency: int = 10,
        respect_robots: bool = True,
        include_subdomains: bool = False,
        strip_query: bool = True,
        force_https: bool = False,
        timeout: int = 15,
        use_playwright: bool = False,
        js_wait_until: str = "networkidle",
        use_sitemap_seeds: bool = True,
        sitemap_limit: int = 2000
    ):
        self.start_url = normalize_url(start_url, strip_query=strip_query, force_https=force_https)
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.concurrency = concurrency
        self.respect_robots = respect_robots
        self.include_subdomains = include_subdomains
        self.strip_query = strip_query
        self.force_https = force_https
        self.timeout = timeout
        self.use_playwright = use_playwright
        self.js_wait_until = js_wait_until
        self.use_sitemap_seeds = use_sitemap_seeds
        self.sitemap_limit = sitemap_limit

        self.origin = f"{urlsplit(self.start_url).scheme}://{urlsplit(self.start_url).netloc}"
        self.visited: Set[str] = set()
        self.pages: Dict[str, Page] = {}
        self.errors: Dict[str, str] = {}
        self.robots_txt: Optional[str] = None
        self.disallow_rules: List[re.Pattern] = []

    async def fetch_text_aiohttp(self, session: aiohttp.ClientSession, url: str) -> Tuple[int, Optional[str], Optional[str], str]:
        try:
            async with session.get(url, allow_redirects=True, timeout=self.timeout) as resp:
                ct = resp.headers.get("Content-Type", "")
                text = await resp.text(errors="ignore") if is_probably_html(ct) else None
                return resp.status, ct, text, str(resp.url)
        except Exception:
            return 0, None, None, url

    async def fetch_text_playwright(self, browser, url: str) -> Tuple[int, Optional[str], Optional[str], str]:
        # Create a lightweight context per page to isolate storage
        context = await browser.new_context(user_agent=USER_AGENT)
        page = await context.new_page()
        status = 0
        ct = None
        try:
            resp = await page.goto(url, wait_until=self.js_wait_until, timeout=self.timeout * 1000)
            if resp:
                status = resp.status
                try:
                    ct = resp.headers.get("content-type")
                except Exception:
                    ct = None
            html = await page.content()
            final_url = page.url
            return status, ct or "text/html", html, final_url
        except Exception:
            return 0, None, None, url
        finally:
            await context.close()

    async def head_status(self, session: aiohttp.ClientSession, url: str) -> Tuple[int, Optional[str], str]:
        try:
            async with session.get(url, allow_redirects=True, timeout=self.timeout) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), str(resp.url)
        except Exception:
            return 0, None, url

    async def fetch_robots(self, session: aiohttp.ClientSession):
        robots_url = urljoin(self.origin, "/robots.txt")
        try:
            async with session.get(robots_url, timeout=self.timeout) as resp:
                if resp.status == 200:
                    self.robots_txt = await resp.text()
                    self.disallow_rules = self._parse_robots(self.robots_txt)
        except Exception:
            pass

    def _parse_robots(self, txt: str) -> List[re.Pattern]:
        rules = []
        current_agent_global = False
        for line in txt.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("user-agent:"):
                agent = line.split(":", 1)[1].strip()
                current_agent_global = (agent == "*" or agent.lower() in USER_AGENT.lower())
            elif current_agent_global and line.lower().startswith("disallow:"):
                path = line.split(":", 1)[1].strip()
                if path:
                    pattern = "^" + re.escape(path).replace("\\*", ".*")
                    rules.append(re.compile(pattern, re.I))
        return rules

    def allowed_by_robots(self, url: str) -> bool:
        if not self.respect_robots or not self.disallow_rules:
            return True
        path = urlsplit(url).path
        for r in self.disallow_rules:
            if r.search(path):
                return False
        return True

    async def discover_sitemaps(self, session: aiohttp.ClientSession) -> List[str]:
        # Find sitemap URLs from robots.txt or default /sitemap.xml
        sitemaps = []
        if self.robots_txt:
            for line in self.robots_txt.splitlines():
                if line.lower().startswith("sitemap:"):
                    sm = line.split(":", 1)[1].strip()
                    if sm:
                        sitemaps.append(sm)
        if not sitemaps:
            sitemaps.append(urljoin(self.origin, "/sitemap.xml"))
        return list(dict.fromkeys(sitemaps))

    async def parse_sitemap_urls(self, session: aiohttp.ClientSession, sitemap_url: str, limit: int, collected: Set[str]) -> None:
        if ET is None:
            return
        try:
            async with session.get(sitemap_url, timeout=self.timeout) as resp:
                if resp.status != 200:
                    return
                content = await resp.text(errors="ignore")
        except Exception:
            return

        try:
            tree = ET.fromstring(content.encode("utf-8", errors="ignore"))
        except Exception:
            return

        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        # sitemap index
        for loc in tree.findall(".//sm:sitemap/sm:loc", ns):
            if len(collected) >= limit:
                return
            sub = loc.text.strip()
            if sub:
                await self.parse_sitemap_urls(session, sub, limit, collected)
                if len(collected) >= limit:
                    return
        # urlset
        for loc in tree.findall(".//sm:url/sm:loc", ns):
            if len(collected) >= limit:
                return
            u = loc.text.strip()
            if u:
                nu = normalize_url(u, strip_query=self.strip_query, force_https=self.force_https)
                if same_site(self.start_url, nu, self.include_subdomains):
                    collected.add(nu)
                if len(collected) >= limit:
                    return

    async def get_sitemap_seeds(self, session: aiohttp.ClientSession) -> List[str]:
        if not self.use_sitemap_seeds:
            return []
        sm_urls = await self.discover_sitemaps(session)
        collected: Set[str] = set()
        for sm in sm_urls:
            await self.parse_sitemap_urls(session, sm, self.sitemap_limit, collected)
            if len(collected) >= self.sitemap_limit:
                break
        return list(collected)

    async def crawl(self, progress_cb=None):
        connector = aiohttp.TCPConnector(limit_per_host=self.concurrency, ssl=False)
        headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8"}
        async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
            await self.fetch_robots(session)
            seeds = []
            if self.use_sitemap_seeds:
                try:
                    seeds = await self.get_sitemap_seeds(session)
                except Exception:
                    seeds = []

            q: deque = deque()
            # Enqueue start and seeds as depth 0
            initial = [self.start_url] + [u for u in seeds if u != self.start_url]
            for u in initial:
                nu = normalize_url(u, strip_query=self.strip_query, force_https=self.force_https)
                if nu not in self.visited and not looks_like_asset(nu) and self.allowed_by_robots(nu):
                    self.visited.add(nu)
                    q.append((nu, 0, None))

            sem = asyncio.Semaphore(self.concurrency)

            # Playwright context
            browser = None
            if self.use_playwright:
                if async_playwright is None:
                    st.warning("Playwright is not installed; falling back to HTTP fetching.")
                else:
                    pw = await async_playwright().start()
                    browser = await pw.chromium.launch(headless=True)

            async def fetcher(url):
                if browser:
                    return await self.fetch_text_playwright(browser, url)
                else:
                    return await self.fetch_text_aiohttp(session, url)

            async def worker():
                while q and len(self.pages) < self.max_pages:
                    url, depth, referrer = q.popleft()
                    if depth > self.max_depth:
                        continue
                    if looks_like_asset(url):
                        continue
                    if not same_site(self.start_url, url, self.include_subdomains):
                        continue
                    if not self.allowed_by_robots(url):
                        continue

                    async with sem:
                        status, content_type, text, final_url = await fetcher(url)

                        final_url_norm = normalize_url(final_url or url, strip_query=self.strip_query, force_https=self.force_https)
                        is_redirect = final_url_norm != url

                        page = Page(
                            url=url,
                            final_url=final_url_norm,
                            status=status,
                            content_type=content_type,
                            depth=depth,
                            is_redirect=is_redirect,
                            silo=get_silo_from_path(final_url_norm),
                        )
                        if referrer:
                            page.referrers.add(referrer)

                        if status == 200 and text and is_probably_html(content_type):
                            soup = BeautifulSoup(text, "lxml")
                            page.title = get_text(soup, "title")
                            page.h1 = get_text(soup, "h1")
                            page.canonical = extract_canonical(soup, final_url_norm)
                            page.meta_noindex, page.meta_nofollow = detect_meta_robots(soup)

                            # Breadcrumbs (JSON-LD)
                            crumbs = extract_breadcrumbs(soup, final_url_norm)
                            if crumbs:
                                names, urls = zip(*crumbs)
                                page.breadcrumbs_text = list(names)
                                page.breadcrumbs_urls = list(urls)

                            links = extract_links(text, final_url_norm)
                            internal_links = []
                            for href, nofollow in links:
                                if not href:
                                    continue
                                if looks_like_asset(href):
                                    continue
                                if not same_site(self.start_url, href, self.include_subdomains):
                                    continue
                                norm_href = normalize_url(href, strip_query=self.strip_query, force_https=self.force_https)
                                internal_links.append(norm_href)
                                if nofollow:
                                    page.out_links_nofollow.add(norm_href)

                            page.out_links = list(dict.fromkeys(internal_links))

                            # Enqueue children
                            for child in page.out_links:
                                if child not in self.visited and len(self.pages) + len(q) < self.max_pages:
                                    self.visited.add(child)
                                    q.append((child, depth + 1, final_url_norm))

                        self.pages[final_url_norm] = page
                        if progress_cb:
                            progress_cb(len(self.pages), self.max_pages)

            workers = [asyncio.create_task(worker()) for _ in range(self.concurrency)]
            await asyncio.gather(*workers)

            if browser:
                await browser.close()
                # Stop playwright
                try:
                    await pw.stop()
                except Exception:
                    pass

        # Build incoming links
        for url, page in self.pages.items():
            for out_url in page.out_links:
                if out_url in self.pages:
                    self.pages[out_url].in_links.add(url)

        return self.pages


# ---------------------------
# Topic clustering (embeddings)
# ---------------------------

def build_topic_silos(pages: Dict[str, Page], n_topics: int = 6) -> Tuple[Dict[str, str], Dict[int, str]]:
    """
    Returns:
      - silo_override: {url: "topic-<k>: <name>"}
      - topic_names: {k: "<name>"}
    """
    if SentenceTransformer is None or KMeans is None or TfidfVectorizer is None:
        raise RuntimeError("Topic clustering dependencies missing. Please ensure sentence-transformers and scikit-learn are installed.")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    urls = []
    texts = []

    for u, p in pages.items():
        if p.status == 200:
            t = " ".join([
                p.title or "",
                p.h1 or "",
                urlsplit(u).path.replace("/", " "),
            ]).strip()
            if t:
                urls.append(u)
                texts.append(t)

    if not urls:
        return {}, {}

    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    kmeans = KMeans(n_clusters=n_topics, n_init="auto", random_state=42)
    labels = kmeans.fit_predict(embs)

    # Name clusters via top TF-IDF terms
    topic_docs = defaultdict(list)
    for url, label, doc in zip(urls, labels, texts):
        topic_docs[label].append(doc)
    corpus = [" ".join(topic_docs[i]) for i in range(n_topics)]
    tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
    tfidf_mat = tfidf.fit_transform(corpus)
    terms = np.array(tfidf.get_feature_names_out())

    topic_names = {}
    for i in range(n_topics):
        if tfidf_mat.shape[1] == 0:
            topic_names[i] = f"topic-{i}"
            continue
        row = tfidf_mat[i].toarray().ravel()
        if row.sum() == 0:
            topic_names[i] = f"topic-{i}"
        else:
            top_idx = row.argsort()[-3:][::-1]
            top_terms = [terms[j] for j in top_idx if row[j] > 0]
            topic_names[i] = " / ".join(top_terms) if top_terms else f"topic-{i}"

    silo_override = {}
    for url, label in zip(urls, labels):
        silo_override[url] = f"topic-{label}: {topic_names[label]}"

    return silo_override, topic_names


# ---------------------------
# Analyzer
# ---------------------------

class SiloAnalyzer:
    def __init__(self, pages: Dict[str, Page], origin: str, silo_override: Optional[Dict[str, str]] = None):
        self.pages = pages
        self.origin = origin
        # Build silo mapping: override if provided, else path silo
        self.silo_map: Dict[str, str] = {}
        for u, p in pages.items():
            self.silo_map[u] = silo_override.get(u) if silo_override and u in silo_override else p.silo

        self.graph = nx.DiGraph()
        self._build_graph()
        self._hub_depths: Optional[Dict[str, Optional[int]]] = None
        self._hubs: Optional[Dict[str, str]] = None

    def _build_graph(self):
        for url, p in self.pages.items():
            self.graph.add_node(url, silo=self.silo_map[url], depth=p.depth, status=p.status, title=p.title or "")
            for dst in p.out_links:
                if dst in self.pages:
                    self.graph.add_edge(url, dst)

    def pages_by_silo(self) -> Dict[str, List[str]]:
        silos = defaultdict(list)
        for url in self.pages:
            silos[self.silo_map[url]].append(url)
        return silos

    def cross_silo_edges(self) -> List[Tuple[str, str]]:
        out = []
        for a, b in self.graph.edges():
            if self.silo_map[a] != self.silo_map[b]:
                out.append((a, b))
        return out

    def compute_metrics(self):
        total = len(self.pages)
        by_status = Counter([p.status for p in self.pages.values()])
        max_depth_start = max([p.depth for p in self.pages.values()] + [0])
        max_depth_hub = max([d for d in (self.get_hub_depths().values()) if isinstance(d, int)] + [0])

        by_silo = self.pages_by_silo()
        silo_sizes = {s: len(urls) for s, urls in by_silo.items()}

        return {
            "total_pages": total,
            "by_status": by_status,
            "max_depth_start": max_depth_start,
            "max_depth_hub": max_depth_hub,
            "silo_sizes": silo_sizes,
        }

    def _breadcrumb_hubs(self) -> Dict[str, str]:
        """
        Select hub candidates per silo using breadcrumb frequency.
        Returns {silo: hub_url}
        """
        by_silo = self.pages_by_silo()
        hubs = {}
        counts_per_silo = {s: Counter() for s in by_silo.keys()}
        for u, p in self.pages.items():
            s = self.silo_map[u]
            for bc_url in p.breadcrumbs_urls:
                # consider only breadcrumb URLs within the same silo and within crawled pages
                if bc_url in self.pages and self.silo_map.get(bc_url) == s:
                    counts_per_silo[s][bc_url] += 1
        for s, cnt in counts_per_silo.items():
            if cnt:
                hub, _ = cnt.most_common(1)[0]
                hubs[s] = hub
        return hubs

    def _heurstic_hubs(self) -> Dict[str, str]:
        """
        Fallback: for path-based clusters, try /<silo>/; else choose node with highest in-degree within silo.
        """
        by_silo = self.pages_by_silo()
        hubs = {}
        # In-degree per silo
        indeg = dict(self.graph.in_degree())
        for s, urls in by_silo.items():
            # Try nice path hub
            guess = guess_hub_url_for_silo(self.origin, s)
            if guess in self.pages and self.pages[guess].status == 200:
                hubs[s] = guess
                continue
            # else top in-degree within silo
            best = None
            best_deg = -1
            for u in urls:
                d = indeg.get(u, 0)
                if d > best_deg:
                    best_deg = d
                    best = u
            if best:
                hubs[s] = best
        return hubs

    def get_hubs(self) -> Dict[str, str]:
        if self._hubs is not None:
            return self._hubs
        hubs = self._breadcrumb_hubs()
        # fill missing with heuristic
        heuristic = self._heurstic_hubs()
        for s, h in heuristic.items():
            hubs.setdefault(s, h)
        self._hubs = hubs
        return hubs

    def get_hub_depths(self) -> Dict[str, Optional[int]]:
        if self._hub_depths is not None:
            return self._hub_depths

        hubs = self.get_hubs()
        depths: Dict[str, Optional[int]] = {u: None for u in self.pages.keys()}
        by_silo = self.pages_by_silo()

        for s, urls in by_silo.items():
            if s not in hubs:
                continue
            hub = hubs[s]
            # Restrict to pages in this silo
            silo_nodes = set(urls)
            subG = self.graph.subgraph(silo_nodes).copy()
            try:
                dist = nx.single_source_shortest_path_length(subG, hub)
            except Exception:
                dist = {}
            for u, d in dist.items():
                depths[u] = d

        self._hub_depths = depths
        return depths

    def detect_issues(self, depth_mode: str = "start") -> List[Dict]:
        """
        depth_mode: "start" or "hub"
        """
        issues = []
        use_hub = depth_mode == "hub"
        hub_depths = self.get_hub_depths()

        # 1) Broken pages (4xx/5xx)
        broken = [u for u, p in self.pages.items() if p.status >= 400]
        if broken:
            issues.append({
                "severity": "high",
                "issue": "Broken pages (4xx/5xx)",
                "count": len(broken),
                "examples": broken[:10]
            })

        # 2) Deep pages
        deep_pages = []
        for u, p in self.pages.items():
            if p.status != 200:
                continue
            if use_hub:
                d = hub_depths.get(u)
                if isinstance(d, int) and d > 4:
                    deep_pages.append(u)
            else:
                if p.depth > 4:
                    deep_pages.append(u)
        if deep_pages:
            label = "Pages are buried deep (>4 clicks from hub)" if use_hub else "Pages are buried deep (>4 clicks from start)"
            issues.append({
                "severity": "medium",
                "issue": label,
                "count": len(deep_pages),
                "examples": deep_pages[:10]
            })

        # 3) Orphans (no inlinks) excluding seeds at depth 0
        orphans = [u for u, p in self.pages.items() if len(p.in_links) == 0 and p.depth > 0 and p.status == 200]
        if orphans:
            issues.append({
                "severity": "high",
                "issue": "Orphan pages (no internal inlinks)",
                "count": len(orphans),
                "examples": orphans[:10]
            })

        # 4) Excessive cross-silo linking per page (>50%)
        cross_silo = []
        for u, p in self.pages.items():
            if p.status != 200 or not p.out_links:
                continue
            own = self.silo_map[u]
            cross = sum(1 for v in p.out_links if self.pages.get(v) and self.silo_map[v] != own)
            ratio = cross / max(1, len(p.out_links))
            if ratio > 0.5:
                cross_silo.append((u, f"{int(ratio*100)}%"))
        if cross_silo:
            issues.append({
                "severity": "medium",
                "issue": "Pages with excessive cross-silo outgoing links (>50%)",
                "count": len(cross_silo),
                "examples": [f"{u} ({r})" for u, r in cross_silo[:10]]
            })

        # 5) Hub presence/strength per silo
        hubs = self.get_hubs()
        silos = self.pages_by_silo()
        indeg = dict(self.graph.in_degree())
        for silo, urls in silos.items():
            hub = hubs.get(silo)
            if not hub:
                issues.append({
                    "severity": "medium",
                    "issue": f"Silo '{silo}' has no clear hub",
                    "count": len(urls),
                    "examples": urls[:5]
                })
                continue
            # coverage: % of silo pages directly linked from hub
            out = set(self.pages[hub].out_links)
            silo_urls = set(urls) - {hub}
            direct = len([u for u in silo_urls if u in out])
            coverage = (direct / max(1, len(silo_urls))) * 100
            if coverage < 40 and len(silo_urls) >= 3:
                issues.append({
                    "severity": "low",
                    "issue": f"Weak hub for silo '{silo}' (hub links directly to only {int(coverage)}% of silo pages)",
                    "count": len(silo_urls),
                    "examples": list(silo_urls - out)[:10]
                })

        # 6) Duplicate titles across site
        titles = defaultdict(list)
        for u, p in self.pages.items():
            if p.status == 200 and p.title:
                key = p.title.strip().lower()
                titles[key].append(u)
        dup_titles = [urls for k, urls in titles.items() if len(urls) > 1]
        if dup_titles:
            flat = sum(dup_titles, [])
            issues.append({
                "severity": "low",
                "issue": "Duplicate <title> across multiple pages",
                "count": len(flat),
                "examples": [", ".join(group[:3]) for group in dup_titles[:3]]
            })

        # 7) Canonical tag points to a different silo
        canon_mismatch = []
        for u, p in self.pages.items():
            if p.status == 200 and p.canonical:
                c_norm = normalize_url(p.canonical)
                if c_norm in self.pages and self.silo_map[c_norm] != self.silo_map[u]:
                    canon_mismatch.append((u, c_norm))
        if canon_mismatch:
            issues.append({
                "severity": "medium",
                "issue": "Canonical points to a different silo",
                "count": len(canon_mismatch),
                "examples": [f"{u} -> {c}" for u, c in canon_mismatch[:10]]
            })

        # 8) Noindex pages with many inlinks
        noindex_heavy = [u for u, p in self.pages.items() if p.meta_noindex and len(p.in_links) >= 3]
        if noindex_heavy:
            issues.append({
                "severity": "low",
                "issue": "Noindex pages with many internal inlinks",
                "count": len(noindex_heavy),
                "examples": noindex_heavy[:10]
            })

        # 9) Many parameterized URLs
        param_pages = [u for u in self.pages if urlsplit(u).query]
        if len(param_pages) >= 5:
            issues.append({
                "severity": "low",
                "issue": "Many internal pages with query parameters (could fragment silos)",
                "count": len(param_pages),
                "examples": param_pages[:10]
            })

        return issues

    def cross_silo_matrix(self) -> pd.DataFrame:
        silos = sorted(set(self.silo_map.values()))
        idx = {s: i for i, s in enumerate(silos)}
        mat = np.zeros((len(silos), len(silos)), dtype=int)
        for a, b in self.graph.edges():
            sa = self.silo_map[a]
            sb = self.silo_map[b]
            mat[idx[sa], idx[sb]] += 1
        df = pd.DataFrame(mat, index=silos, columns=silos)
        return df


# ---------------------------
# Visualization helpers
# ---------------------------

def render_pyvis_graph(pages: Dict[str, Page], silo_map: Dict[str, str], hub_urls: Set[str] = None, hub_depths: Dict[str, Optional[int]] = None, height="650px"):
    net = Network(height=height, width="100%", notebook=False, bgcolor="#0f1117", font_color="white", directed=True)
    silo_colors = {}
    palette = ["#6EE7B7", "#93C5FD", "#FDE68A", "#FCA5A5", "#C4B5FD", "#F9A8D4", "#A7F3D0", "#FCD34D", "#FDBA74", "#BFDBFE", "#34D399"]
    def color_for(silo):
        if silo not in silo_colors:
            silo_colors[silo] = palette[len(silo_colors) % len(palette)]
        return silo_colors[silo]

    hub_urls = hub_urls or set()
    for url, p in pages.items():
        silo = silo_map[url]
        hd = hub_depths.get(url) if hub_depths else None
        label = f"{silo}: {urlsplit(url).path or '/'}"
        title = f"<b>{p.title or url}</b><br>Start depth: {p.depth}<br>Hub depth: {hd if hd is not None else '—'}<br>Status: {p.status}<br>Silo: {silo}"
        shape = "star" if url in hub_urls else "dot"
        size = 16 if url in hub_urls else (12 if p.depth <= 1 else 8)
        net.add_node(url, label=label, title=title, color=color_for(silo), shape=shape, size=size)

    for url, p in pages.items():
        for dst in p.out_links:
            if dst in pages:
                color = "#94A3B8" if silo_map[url] == silo_map[dst] else "#F87171"
                width = 1 if color == "#94A3B8" else 1.5
                net.add_edge(url, dst, color=color, width=width, arrows="to")

    html = net.generate_html()
    return html


def build_html_report(origin: str, metrics: Dict, issues: List[Dict], df_silos: pd.DataFrame, df_matrix: pd.DataFrame, df_pages: pd.DataFrame, depth_mode: str) -> str:
    template = Template("""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Silo Report - {{ origin }}</title>
<style>
body { font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; color: #111827; }
h1, h2, h3 { color: #111827; }
.stat { display: inline-block; margin-right: 24px; padding: 8px 12px; background: #f3f4f6; border-radius: 8px; }
.table { border-collapse: collapse; width: 100%; margin: 12px 0 24px; }
.table th, .table td { border: 1px solid #e5e7eb; padding: 8px; font-size: 14px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; color: white; }
.badge.high { background: #ef4444; }
.badge.medium { background: #f59e0b; }
.badge.low { background: #eab308; color: #111827; }
.small { color: #6b7280; font-size: 12px; }
</style>
</head>
<body>
<h1>Website Silo Report</h1>
<div class="small">{{ origin }}</div>

<h2>Summary</h2>
<div class="stat">Pages: <b>{{ metrics.total_pages }}</b></div>
<div class="stat">2xx: <b>{{ metrics.by_status_2xx }}</b></div>
<div class="stat">Max depth (start): <b>{{ metrics.max_depth_start }}</b></div>
<div class="stat">Max depth (hub): <b>{{ metrics.max_depth_hub }}</b></div>
<div class="stat">Depth mode used: <b>{{ depth_mode }}</b></div>

<h2>Silo sizes</h2>
{{ df_silos_html | safe }}

<h2>Cross-silo link matrix</h2>
{{ df_matrix_html | safe }}

<h2>Issues</h2>
{% if not issues %}
<p>No structural issues detected by current heuristics.</p>
{% else %}
  <table class="table">
    <thead><tr><th>Severity</th><th>Issue</th><th>Count</th><th>Examples</th></tr></thead>
    <tbody>
    {% for it in issues %}
      <tr>
        <td><span class="badge {{ it.severity }}">{{ it.severity }}</span></td>
        <td>{{ it.issue }}</td>
        <td>{{ it.count }}</td>
        <td>
          {% if it.examples %}
            <div class="small">{{ it.examples | join("<br/>") | safe }}</div>
          {% endif %}
        </td>
      </tr>
    {% endfor %}
    </tbody>
  </table>
{% endif %}

<h2>Pages</h2>
{{ df_pages_html | safe }}

<p class="small">Generated by SiloAuditor 2.0</p>
</body>
</html>
    """)
    by_status_2xx = sum(v for k, v in metrics["by_status"].items() if 200 <= k < 300)
    df_silos_html = df_silos.to_html(index=False, classes=["table"])
    df_matrix_html = df_matrix.to_html(classes=["table"])
    # Limit pages in report to 5000 for weight
    dfp = df_pages.copy()
    if len(dfp) > 5000:
        dfp = dfp.head(5000)
    df_pages_html = dfp.to_html(index=False, classes=["table"])
    html = template.render(
        origin=origin,
        metrics={
            "total_pages": metrics["total_pages"],
            "by_status_2xx": by_status_2xx,
            "max_depth_start": metrics["max_depth_start"],
            "max_depth_hub": metrics["max_depth_hub"],
        },
        issues=issues,
        df_silos_html=df_silos_html,
        df_matrix_html=df_matrix_html,
        df_pages_html=df_pages_html,
        depth_mode=depth_mode
    )
    return html


# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="Silo Structure Auditor Pro", page_icon="🧭", layout="wide")
st.title("🧭 Website Silo Structure Auditor — Pro")
st.caption("JS-rendered crawling, sitemaps, topic clustering, breadcrumbs, hub depth, and HTML/PDF reporting.")

with st.sidebar:
    st.header("Crawl settings")
    start_url = st.text_input("Start URL", placeholder="https://www.example.com/", value="")
    max_pages = st.number_input("Max pages", min_value=1, max_value=20000, value=800, step=50)
    max_depth = st.number_input("Max depth (from seeds)", min_value=1, max_value=25, value=6, step=1)
    concurrency = st.slider("Concurrency", min_value=1, max_value=24, value=8)
    respect_robots = st.checkbox("Respect robots.txt", value=True)
    include_subdomains = st.checkbox("Include subdomains", value=False)
    strip_query = st.checkbox("Strip query parameters", value=True)
    force_https = st.checkbox("Force HTTPS", value=False)

    st.divider()
    st.header("Advanced")
    use_playwright = st.checkbox("Render JavaScript (Playwright)", value=False, help="Renders pages in a headless browser to capture JS-inserted links.")
    js_wait_until = st.selectbox("JS wait strategy", options=["networkidle", "load", "domcontentloaded"], index=0)
    use_sitemap_seeds = st.checkbox("Seed with sitemap URLs", value=True, help="Discover sitemap(s) and enqueue URLs as crawl seeds.")
    sitemap_limit = st.number_input("Sitemap seeds limit", min_value=1, max_value=20000, value=2000, step=100)

    st.divider()
    st.header("Silos & Depth")
    topic_clustering = st.checkbox("Topic-based silos (embeddings)", value=False, help="Cluster pages by semantic similarity of title/H1.")
    n_topics = st.slider("Number of topics", min_value=2, max_value=20, value=6, disabled=not topic_clustering)
    depth_mode = st.selectbox("Depth metric for 'deep page' checks", options=["from start", "from hub"], index=1)

    run_btn = st.button("Start Crawl", type="primary", use_container_width=True)

# Session state
if "pages" not in st.session_state:
    st.session_state.pages = None
    st.session_state.origin = None
    st.session_state.crawl_time = None
    st.session_state.silo_override = None
    st.session_state.topic_names = None

def run_crawl():
    st.session_state.pages = None
    st.session_state.origin = None
    st.session_state.crawl_time = None
    st.session_state.silo_override = None
    st.session_state.topic_names = None

    if not start_url:
        st.warning("Please enter a start URL.")
        return

    progress = st.progress(0)
    status_txt = st.empty()

    def progress_cb(done, total):
        ratio = min(1.0, done / max(1, total))
        progress.progress(ratio)
        status_txt.write(f"Crawled {done}/{total} pages...")

    crawler = Crawler(
        start_url=start_url,
        max_pages=int(max_pages),
        max_depth=int(max_depth),
        concurrency=int(concurrency),
        respect_robots=bool(respect_robots),
        include_subdomains=bool(include_subdomains),
        strip_query=bool(strip_query),
        force_https=bool(force_https),
        timeout=20,
        use_playwright=bool(use_playwright),
        js_wait_until=js_wait_until,
        use_sitemap_seeds=bool(use_sitemap_seeds),
        sitemap_limit=int(sitemap_limit)
    )

    start = time.time()
    pages = asyncio.run(crawler.crawl(progress_cb=progress_cb))
    elapsed = time.time() - start

    st.session_state.pages = pages
    st.session_state.origin = crawler.origin
    st.session_state.crawl_time = elapsed

if run_btn:
    run_crawl()

if st.session_state.pages:
    pages = st.session_state.pages
    origin = st.session_state.origin
    elapsed = st.session_state.crawl_time

    # Optional topic-based silo override
    silo_override = {}
    topic_names = None
    if topic_clustering:
        try:
            with st.spinner("Computing embeddings and clustering topics..."):
                silo_override, topic_names = build_topic_silos(pages, n_topics=n_topics)
        except Exception as e:
            st.warning(f"Topic clustering unavailable: {e}")
            silo_override = {}
            topic_names = None

    st.session_state.silo_override = silo_override or {}
    st.session_state.topic_names = topic_names

    analyzer = SiloAnalyzer(pages, origin, silo_override=silo_override or None)
    metrics = analyzer.compute_metrics()

    colA, colB, colC, colD, colE = st.columns(5)
    with colA:
        st.metric("Pages crawled", metrics["total_pages"])
    with colB:
        st.metric("2xx pages", sum(v for k, v in metrics["by_status"].items() if 200 <= k < 300))
    with colC:
        st.metric("Max depth (start)", metrics["max_depth_start"])
    with colD:
        st.metric("Max depth (hub)", metrics["max_depth_hub"])
    with colE:
        st.metric("Time (s)", f"{elapsed:.1f}")

    if topic_names:
        with st.expander("Topic clusters legend"):
            df_topics = pd.DataFrame([{"Topic": f"topic-{k}", "Label": v} for k, v in topic_names.items()])
            st.dataframe(df_topics, use_container_width=True, height=200)

    st.subheader("Silos")
    by_silo = analyzer.pages_by_silo()
    silo_sizes = pd.DataFrame(
        sorted({s: len(u) for s, u in by_silo.items()}.items(), key=lambda x: (-x[1], x[0])),
        columns=["Silo", "Pages"]
    )
    st.dataframe(silo_sizes, use_container_width=True, height=240)

    # Cross-silo matrix
    with st.expander("Cross-silo link matrix"):
        df_mat = analyzer.cross_silo_matrix()
        st.dataframe(df_mat.style.background_gradient(cmap="Blues"), use_container_width=True, height=320)

    # Graph
    st.subheader("Site graph (internal links)")
    st.caption("Grey edges = within silo. Red edges = cross-silo links. Stars = hub candidates.")
    hubs = analyzer.get_hubs()
    hub_set = set(hubs.values())
    hub_depths = analyzer.get_hub_depths()
    graph_html = render_pyvis_graph(pages, analyzer.silo_map, hub_urls=hub_set, hub_depths=hub_depths)
    st.components.v1.html(graph_html, height=700, scrolling=True)

    # Issues
    st.subheader("Silo issues")
    mode = "hub" if depth_mode == "from hub" else "start"
    issues = analyzer.detect_issues(depth_mode=mode)
    if not issues:
        st.success("No structural issues detected by current heuristics.")
    else:
        for it in issues:
            badge = "🔴" if it["severity"] == "high" else "🟠" if it["severity"] == "medium" else "🟡"
            st.markdown(f"{badge} {it['issue']} — {it['count']}")
            if it.get("examples"):
                with st.expander("Examples"):
                    st.write("\n".join(str(x) for x in it["examples"]))

    # Pages table
    st.subheader("Pages")
    def row(u: str, p: Page):
        return {
            "URL": u,
            "Status": p.status,
            "Depth (start)": p.depth,
            "Depth (hub)": analyzer.get_hub_depths().get(u),
            "Silo": analyzer.silo_map[u],
            "Title": p.title or "",
            "H1": p.h1 or "",
            "Inlinks": len(p.in_links),
            "Outlinks": len(p.out_links),
            "Noindex": p.meta_noindex,
            "Canonical": p.canonical or "",
            "Breadcrumbs": " > ".join(p.breadcrumbs_text) if p.breadcrumbs_text else "",
        }

    df_pages = pd.DataFrame([row(u, p) for u, p in pages.items()]).sort_values(["Silo", "Depth (hub)", "Depth (start)", "URL"])
    st.dataframe(df_pages, use_container_width=True, height=420)

    # Export & Reports
    with st.expander("Export and Reports"):
        csv_pages = df_pages.to_csv(index=False)
        st.download_button("Download pages CSV", data=csv_pages, file_name="silo_pages.csv", mime="text/csv")

        # Issues CSV
        flat_issues = []
        for it in issues:
            exs = it.get("examples") or [""]
            for e in exs:
                flat_issues.append({"severity": it["severity"], "issue": it["issue"], "example": e})
        df_issues = pd.DataFrame(flat_issues) if flat_issues else pd.DataFrame(columns=["severity", "issue", "example"])
        csv_issues = df_issues.to_csv(index=False)
        st.download_button("Download issues CSV", data=csv_issues, file_name="silo_issues.csv", mime="text/csv")

        # HTML Report
        report_html = build_html_report(
            origin,
            metrics,
            issues,
            df_silos=silo_sizes,
            df_matrix=analyzer.cross_silo_matrix(),
            df_pages=df_pages,
            depth_mode=depth_mode
        )
        st.download_button("Download HTML report", data=report_html.encode("utf-8"), file_name="silo_report.html", mime="text/html")

        # PDF Report (requires wkhtmltopdf if using pdfkit)
        if pdfkit:
            try:
                pdf_bytes = pdfkit.from_string(report_html, False)
                st.download_button("Download PDF report", data=pdf_bytes, file_name="silo_report.pdf", mime="application/pdf")
            except Exception as e:
                st.info("PDF export needs wkhtmltopdf installed and accessible in PATH.")
        else:
            st.info("Install pdfkit (and wkhtmltopdf) for PDF export, or print the HTML report to PDF in your browser.")

else:
    st.info("Enter a start URL and click Start Crawl to begin.")