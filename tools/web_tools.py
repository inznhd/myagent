from __future__ import annotations

import asyncio
import os
import random
from typing import Optional
from urllib.parse import urlparse

import httpx
from safety.controller import SafetyController
from safety.levels import SafetyLevel
from tools.registry import ToolRegistry

MAX_LINKS = 30
CONFIRM_THRESHOLD_BYTES = 40 * 1024  # 40KB

# User-Agent rotation for basic anti-crawl
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
]
RETRY_STATUS_CODES = {403, 406, 429}

# Safety controller references (injected by engine during init)
_safety_controller: Optional[SafetyController] = None


def init_safety_controller(controller: Optional[SafetyController]):
    """Set the safety controller for large content confirmation (injected by engine)."""
    global _safety_controller
    _safety_controller = controller


def register_all(registry: ToolRegistry):
    """Register all web tools."""
    registry.register_tool(web_search, safety_level=SafetyLevel.L2)
    registry.register_tool(web_fetch, safety_level=SafetyLevel.L2)


# ── Tavily Client ──

_tavily_client = None


def _get_tavily_client():
    global _tavily_client
    if _tavily_client is None:
        from tavily import TavilyClient

        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY environment variable is not set")
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


# ── URL Validation ──

def _validate_url(url: str) -> None:
    """Basic URL validation to prevent SSRF."""
    import ipaddress
    import urllib.parse

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")

    host = parsed.hostname or ""
    # Block internal IPs
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            raise ValueError(f"Access to internal address is not allowed: {host}")
    except ValueError:
        # Not an IP (it's a hostname) — allow
        pass
    if host in ("localhost", "localhost.localdomain"):
        raise ValueError("Access to localhost is not allowed")


# ── Content Extraction ──

def _extract_with_trafilatura(html: str, url: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract readable content and links from HTML using trafilatura."""
    import trafilatura

    text = trafilatura.extract(
        html,
        include_links=True,
        include_tables=True,
        include_images=False,
        include_formatting=True,
        output_format="markdown",
        url=url,
        favor_recall=True,  # prefer more content over stricter filtering
    )

    if not text:
        return "", []

    # Extract links from the raw HTML for the link list
    links = _extract_links(html, url)
    return text, links


def _extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Extract (link_text, url) pairs from HTML."""
    import urllib.parse
    from html.parser import HTMLParser

    class LinkExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links: list[tuple[str, str]] = []
            self._in_link = False
            self._text_parts: list[str] = []
            self._href = ""

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self._in_link = True
                self._text_parts = []
                self._href = ""
                for attr, val in attrs:
                    if attr == "href":
                        self._href = val

        def handle_endtag(self, tag):
            if tag == "a" and self._in_link:
                link_text = "".join(self._text_parts).strip() or self._href
                if self._href and not self._href.startswith(("#", "javascript:", "mailto:")):
                    # Resolve relative URLs
                    absolute = urllib.parse.urljoin(base_url, self._href)
                    self.links.append((link_text, absolute))
                self._in_link = False

        def handle_data(self, data):
            if self._in_link:
                self._text_parts.append(data)

    extractor = LinkExtractor()
    extractor.feed(html)

    # Deduplicate by URL
    seen = set()
    deduped = []
    for text, url in extractor.links:
        if url not in seen:
            seen.add(url)
            deduped.append((text, url))
    return deduped[:MAX_LINKS]


# ── Tools ──

async def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for up-to-date information.
    Use this when you need current information, recent events, or facts you don't have in your training data.

    Args:
        query: The search query string (what you want to find)
        max_results: Maximum number of search results to return (1-20, default 5)
    """
    if not query.strip():
        return "Error: query cannot be empty"

    max_results = max(1, min(20, max_results))

    try:
        client = _get_tavily_client()
        response = client.search(query=query, max_results=max_results)
        results = response.get("results", [])

        if not results:
            return f"No results found for: {query}"

        output = [f"Search results for: {query}", ""]
        for i, r in enumerate(results, 1):
            title = r.get("title", "Untitled")
            url = r.get("url", "")
            content = r.get("content", "")
            output.append(f"{i}. {title}")
            output.append(f"   URL: {url}")
            if content:
                content = content[:500] + ("..." if len(content) > 500 else "")
                output.append(f"   Summary: {content}")
            output.append("")

        return "\n".join(output)

    except ValueError as e:
        return f"Error: {e}"
    except ImportError:
        return "Error: tavily-python package is not installed. Run: pip install tavily-python"
    except Exception as e:
        return f"Error during web search: {e}"


async def web_fetch(url: str) -> str:
    """Fetch and read the content of a web page.
    Use this when you have a specific URL and need to read the full content of that page.

    Args:
        url: The full URL of the page to fetch (must start with http:// or https://)
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://, got: {url}"

    try:
        _validate_url(url)
    except ValueError as e:
        return f"Error: {e}"

    # ── [反爬措施 ②] 补充浏览器典型请求头 ──
    # 模拟真实浏览器的请求头集合，降低被识别为爬虫的概率
    base_headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
    }

    # Extract origin for Referer header
    parsed = urlparse(url)
    referer = f"{parsed.scheme}://{parsed.hostname}/"

    last_error = None
    resp = None

    # ── [反爬措施 ①] 复用 AsyncClient 保持 Cookie 会话 ──
    # 同一个 client 对象跨重试保持 Cookie，部分网站第一次请求设置 Cookie 后第二次才放行
    try:
        async with httpx.AsyncClient(
            timeout=30.0, follow_redirects=True, max_redirects=5
        ) as client:
            for i, ua in enumerate(USER_AGENTS):
                if i > 0:
                    # ── [反爬措施 ③] 重试延迟随机化 ──
                    # 固定 sleep 1.0 秒容易被模式识别，随机化后更像人类浏览行为
                    await asyncio.sleep(random.uniform(0.5, 1.5))

                # 每轮请求带上当前 UA 和 Referer，其余基础头由 client 自动携带
                headers = {"User-Agent": ua, "Referer": referer}
                try:
                    resp = await client.get(url, headers=headers)

                    if resp.status_code in RETRY_STATUS_CODES and i < len(USER_AGENTS) - 1:
                        last_error = f"HTTP {resp.status_code}"
                        continue

                    resp.raise_for_status()
                    used_ua = ua  # 记录成功请求的 UA，供后续启发式重试使用
                    break  # success

                except (httpx.TimeoutException, httpx.RequestError) as e:
                    if i < len(USER_AGENTS) - 1:
                        last_error = str(e)
                        continue
                    raise  # last attempt, let outer handler catch it

                except httpx.HTTPStatusError as e:
                    if e.response.status_code in RETRY_STATUS_CODES and i < len(USER_AGENTS) - 1:
                        last_error = f"HTTP {e.response.status_code}"
                        continue
                    raise

        if resp is None:
            return f"Error: All {len(USER_AGENTS)} User-Agents failed, last error: {last_error}"

        content_type = resp.headers.get("content-type", "").lower()
        raw_text = resp.text
        raw_bytes = len(raw_text.encode("utf-8"))

        # ── [DEBUG] Raw content info ──
        # print(f"\n[DEBUG web_fetch] URL: {url}")
        # print(f"[DEBUG web_fetch] Content-Type: {content_type}")
        # print(f"[DEBUG web_fetch] Raw size: {raw_bytes} bytes ({raw_bytes // 1024}KB)")
        # print(f"[DEBUG web_fetch] Raw preview (first 500 chars):")
        # print(f"  {raw_text}")
        # if len(raw_text) > 500:
        #     print(f"  ... (truncated, total {len(raw_text)} chars)")

        # ── Extract content (dispatch by Content-Type) ──
        used_fallback = False
        links: list[tuple[str, str]] = []

        if "text/html" in content_type:
            # HTML — use trafilatura for smart content extraction
            text, links = _extract_with_trafilatura(raw_text, url)

            # ── [反爬措施 ④] 启发式检测：校验页自动重试 ──
            # 部分网站返回 200 + Set-Cookie + 校验页（如 "Checking your browser..."）
            # 正文提取极少时触发，用已有 Cookie 重试一次
            if not text or len(text.strip()) < 200:
                check_text = raw_text.lower()
                if any(kw in check_text for kw in [
                    "enable cookies", "verify you are human",
                    "please enable javascript", "checking your browser",
                    "just a moment", "you need to enable javascript",
                    "enable javascript",
                ]):
                    resp = await client.get(
                        url,
                        headers={"User-Agent": used_ua, "Referer": referer},
                    )
                    raw_text = resp.text
                    text, links = _extract_with_trafilatura(raw_text, url)

            if not text:
                text = _fallback_extract(raw_text)
                used_fallback = True
                if not text:
                    return f"Error: could not extract any content from {url}"
            else:
                used_fallback = False

            # ── [DEBUG] Cleaned content info ──
            # cleaned_bytes = len(text.encode("utf-8"))
            # reduction_pct = (1 - cleaned_bytes / raw_bytes) * 100 if raw_bytes > 0 else 0
            # print(f"[DEBUG web_fetch] Extraction method: {'fallback (regex)' if used_fallback else 'trafilatura'}")
            # print(f"[DEBUG web_fetch] Cleaned size: {cleaned_bytes} bytes ({cleaned_bytes // 1024}KB)")
            # print(f"[DEBUG web_fetch] Size reduction: {reduction_pct:.1f}%")
            # print(f"[DEBUG web_fetch] Cleaned preview (first 500 chars):")
            # print(f"  {text}")
            # if len(text) > 500:
            #     print(f"  ... (truncated, total {len(text)} chars)")

        elif "text/plain" in content_type:
            # Plain text — no cleaning needed, use directly
            text = raw_text
            # print(f"[DEBUG web_fetch] Type: plain text, no extraction needed")

        elif any(t in content_type for t in ["application/json", "text/json"]):
            # JSON — prettify for readability
            try:
                import json as json_mod
                text = json_mod.dumps(json_mod.loads(raw_text), indent=2, ensure_ascii=False)
            except Exception:
                text = raw_text
            # print(f"[DEBUG web_fetch] Type: JSON, prettified")

        elif any(t in content_type for t in ["application/xml", "text/xml"]):
            # XML — use directly
            text = raw_text
            # print(f"[DEBUG web_fetch] Type: XML, no extraction needed")

        elif "text/markdown" in content_type:
            # Markdown — use directly
            text = raw_text
            # print(f"[DEBUG web_fetch] Type: markdown, no extraction needed")

        elif "text/csv" in content_type:
            # CSV — use directly
            text = raw_text
            # print(f"[DEBUG web_fetch] Type: CSV, no extraction needed")

        elif "application/pdf" in content_type:
            return f"Error: PDF content type is not supported yet for {url}. Try using a search API to find text-based summaries."

        else:
            return (
                f"Error: Unsupported content type '{content_type}' for {url}. "
                f"Cannot extract text from binary or non-text content."
            )

        # ── Assemble the final output ──
        result_lines = [f"URL: {url}", "", text]
        if links:
            result_lines.append("")
            result_lines.append("--- Links found on this page ---")
            for link_text, link_url in links:
                result_lines.append(f"  - [{link_text}]({link_url})")

        final_output = "\n".join(result_lines)

        # ── [DEBUG] Final output size ──
        # output_bytes = len(final_output.encode("utf-8"))
        # print(f"[DEBUG web_fetch] Final output size: {output_bytes} bytes ({output_bytes // 1024}KB)")

        # ── 40KB confirmation check on the FINAL output ──
        output_bytes = len(final_output.encode("utf-8"))
        if output_bytes > CONFIRM_THRESHOLD_BYTES and _safety_controller is not None:
            size_kb = output_bytes // 1024
            allowed = _safety_controller.confirm(
                "web_fetch",
                {
                    "url": url,
                    "size_bytes": output_bytes,
                    "size_kb": size_kb,
                },
            )
            if not allowed:
                return f"[CANCELLED] User declined to fetch a large page ({size_kb}KB)"

        return final_output

    except httpx.TimeoutException:
        return f"Error: Request timed out after 30 seconds: {url}"
    except httpx.HTTPStatusError as e:
        return f"Error: HTTP {e.response.status_code} when fetching {url}"
    except httpx.RequestError as e:
        return f"Error: Request failed for {url}: {e}"
    except Exception as e:
        return f"Error fetching page: {e}"


def _fallback_extract(html: str) -> str:
    """Fallback: simple text extraction when trafilatura fails."""
    import re

    # Remove script, style, nav, footer, etc.
    html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<nav[^>]*>.*?</nav>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<footer[^>]*>.*?</footer>", "", html, flags=re.DOTALL | re.IGNORECASE)

    # Replace tags with newlines
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"</p>", "\n\n", html, flags=re.IGNORECASE)
    html = re.sub(r"</?(?:h[1-6]|div|li|tr|td|th)[^>]*>", "\n", html)

    # Remove remaining tags
    html = re.sub(r"<[^>]+>", " ", html)

    # Unescape entities and normalize
    import html as html_mod
    text = html_mod.unescape(html)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)

    text = text.strip()
    return text
