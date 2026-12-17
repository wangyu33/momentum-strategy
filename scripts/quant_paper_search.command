#!/bin/bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    printf '%s\n' 'Usage: quant_paper_search.command <arxiv|openalex|arxiv-id> <query_or_ids> [limit]' >&2
    exit 2
fi

MODE="$1"
QUERY="${2:-}"
LIMIT="${3:-5}"

exec python3 - "$MODE" "$QUERY" "$LIMIT" <<'PY'
import json
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

mode = sys.argv[1]
query = sys.argv[2]
limit = max(1, min(int(sys.argv[3]), 15))

def fetch_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": "quant-paper-research/1.0 (mailto:quant@research.local)"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()

if mode == "arxiv":
    params = {"search_query": query, "start": 0, "max_results": limit, "sortBy": "relevance", "sortOrder": "descending"}
    root = ET.fromstring(fetch_url("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        out.append({
            "date": (e.findtext("a:published", "", ns) or "")[:10],
            "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
            "authors": ", ".join(a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:4]),
            "url": e.findtext("a:id", "", ns),
            "summary": " ".join((e.findtext("a:summary", "", ns) or "").split())[:500],
        })
    print(json.dumps(out, ensure_ascii=False, indent=2))
elif mode == "arxiv-id":
    root = ET.fromstring(fetch_url("https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(query)))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        out.append({
            "date": (e.findtext("a:published", "", ns) or "")[:10],
            "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
            "authors": ", ".join(a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:4]),
            "url": e.findtext("a:id", "", ns),
            "summary": " ".join((e.findtext("a:summary", "", ns) or "").split()),
        })
    print(json.dumps(out, ensure_ascii=False, indent=2))
elif mode == "openalex":
    params = {"filter": f"title.search:{query}", "sort": "cited_by_count:desc", "per-page": limit}
    data = json.loads(fetch_url("https://api.openalex.org/works?" + urllib.parse.urlencode(params)).decode("utf-8"))
    out = []
    for w in data.get("results", []):
        authors = ", ".join(a["author"]["display_name"] for a in w.get("authorships", [])[:4])
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
        out.append({
            "year": w.get("publication_year"),
            "cites": w.get("cited_by_count"),
            "title": w.get("title"),
            "authors": authors,
            "venue": src,
            "doi": w.get("doi"),
        })
    print(json.dumps(out, ensure_ascii=False, indent=2))
else:
    print(f"Unsupported mode: {mode}", file=sys.stderr)
    sys.exit(2)
PY
