"""Local mock of Wikimedia API, a gallery site, Openverse, Europeana and image files (no internet needed)."""
from __future__ import annotations

import hashlib
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image


def pattern(name: str, n: int = 6, px: int = 240) -> Image.Image:
    seed = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    q = (np.random.default_rng(seed).random((n, n)) > 0.5).astype(np.uint8)
    full = np.block([[q, q[:, ::-1]], [q[::-1, :], q[::-1, ::-1]]]) * 255
    return Image.fromarray(full).resize((px, px), Image.NEAREST)


def png_bytes(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def image_for(name: str):
    """name -> PNG bytes. a_rot = rotated copy of a, b_big = resized copy of b, dup_a = identical bytes to a."""
    if name == "dup_a":
        name = "a"
    if name == "a_rot":
        return png_bytes(pattern("a").rotate(90))
    if name == "b_big":
        return png_bytes(pattern("b").resize((400, 400)))
    if name == "tiny":
        return png_bytes(pattern("tiny", px=24))
    return png_bytes(pattern(name))


def ext(license_name, artist="Jane Doe"):
    d = {"Artist": {"value": f'<a href="x">{artist}</a>'}, "ImageDescription": {"value": "<b>A kolam</b>"},
         "DateTimeOriginal": {"value": "2020-01-01"}}
    if license_name:
        d["LicenseShortName"] = {"value": license_name}
    return d


def build_files(base):
    def f(pid, title, img, mime="image/png", lic="CC BY-SA 4.0"):
        return {"pageid": pid, "title": f"File:{title}", "imageinfo": [{
            "url": f"{base}/img/{img}", "descriptionurl": f"{base}/wiki/File:{title}", "mime": mime,
            "width": 240, "height": 240, "sha1": f"sha{pid}", "extmetadata": ext(lic)}]}
    return {
        "Test_cat": [
            f(1, "f1.png", "a.png"), f(2, "f2.png", "b.png", lic="CC BY-NC 4.0"),
            f(3, "f3.png", "missing.png"), f(4, "f4.pdf", "doc.pdf", mime="application/pdf"),
            f(5, "f5.png", "dup_a.png"), f(6, "f6.png", "a_rot.png"),
            f(7, "f7.png", "c.png", lic=""), f(8, "f8.png", "b_big.png"),
        ],
        "Test_cat_sub": [f(9, "f9.png", "d.png", lic="CC0"), f(10, "f10.svg", "x.svg", mime="image/svg+xml")],
    }


GALLERY = {
    1: [("a", "Design A", "Alice"), ("b", "Design B", "Bob")],
    2: [("c", "Design C", "Cara"), ("../private/secret", "Secret", "Zed"), ("broken", "Broken", "Y")],
    3: [("d", "Design D", "Dan")],
}


class H(BaseHTTPRequestHandler):
    base = ""

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        p = u.path
        if p == "/robots.txt":
            return self._send(200, b"User-agent: *\nDisallow: /private/\n", "text/plain")
        if p == "/throttled.png":
            H.throttle_hits = getattr(H, "throttle_hits", 0) + 1
            if H.throttle_hits == 1:
                self.send_response(429)
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            return self._send(200, image_for("thr"), "image/png")
        if p.startswith("/img/") or p.startswith("/private/"):
            name = p.rsplit("/", 1)[1].rsplit(".", 1)[0]
            if name in ("missing", "doc", "x"):
                return self._send(404, b"nope", "text/plain")
            if name == "broken":
                return self._send(200, b"oops this is not an image", "text/plain")
            return self._send(200, image_for(name), "image/png")
        if p == "/w/api.php":
            files = build_files(self.base)
            if q.get("list") == "categorymembers":
                cat = q["cmtitle"].split(":", 1)[1]
                subs = {"Test_cat": ["Category:Test_cat_sub"]}.get(cat, [])
                return self._send(200, json.dumps({"query": {"categorymembers": [{"title": s} for s in subs]}}).encode(), "application/json")
            if q.get("generator") == "categorymembers":
                cat = q["gcmtitle"].split(":", 1)[1]
                allf = files.get(cat, [])
                off = int(q.get("gcmcontinue", "0"))
                page = allf[off:off + 3]          # server-side page size 3 -> forces continuation
                out = {"query": {"pages": {str(x["pageid"]): x for x in page}}}
                if off + 3 < len(allf):
                    out["continue"] = {"gcmcontinue": str(off + 3), "continue": "gcmcontinue||"}
                return self._send(200, json.dumps(out).encode(), "application/json")
            if q.get("generator") == "search":
                page = files["Test_cat"][:2]
                out = {"query": {"pages": {str(x["pageid"] + 100): dict(x, pageid=x["pageid"] + 100, index=i) for i, x in enumerate(page)}}}
                return self._send(200, json.dumps(out).encode(), "application/json")
        if p == "/gallery":
            n = int(q.get("page", "1"))
            items = "".join(
                f'<div class="item"><a class="detail" href="/design/{n}-{i}"><img data-src="/img/{img}.png"></a>'
                f'<span class="name">{t}</span><span class="by">{a}</span></div>' if "private" not in img else
                f'<div class="item"><a class="detail" href="/design/{n}-{i}"><img data-src="/private/secret.png"></a>'
                f'<span class="name">{t}</span><span class="by">{a}</span></div>'
                for i, (img, t, a) in enumerate(GALLERY[n]))
            nxt = f'<a class="next" href="/gallery?page={n + 1}">next</a>' if n < 3 else ""
            html = (f'<html><head><title>Gallery p{n}</title><meta name="author" content="Site Author">'
                    f'</head><body><img src="/static/logo.png"><div id="grid">{items}</div>{nxt}</body></html>')
            return self._send(200, html.encode(), "text/html")
        if p == "/legacy":
            html = ('<html><head><title>Legacy</title></head><body><img src="/static/logo.png"><img src="/img/icon.svg">'
                    '<img src="/img/c.png"><a href="/img/tiny.png">thumb</a></body></html>')
            return self._send(200, html.encode(), "text/html")
        if p == "/openverse/v1/images/":
            res = [{"id": f"ov{i}", "url": f"{self.base}/img/ov{i}.png", "foreign_landing_url": f"{self.base}/ov/{i}",
                    "license": lic, "license_version": "4.0", "creator": f"Creator{i}", "title": f"OV {i}",
                    "provider": "flickr", "tags": [{"name": "kolam"}]} for i, lic in [(1, "by-sa"), (2, "by-nc")]]
            return self._send(200, json.dumps({"results": res, "page_count": 1}).encode(), "application/json")
        if p == "/europeana/search.json":
            items = [
                {"id": "/1/a", "edmIsShownBy": [f"{self.base}/img/missing.png"], "edmPreview": [f"{self.base}/img/eu1.png"],
                 "title": ["EU one"], "rights": ["http://creativecommons.org/licenses/by-nc-sa/4.0/"], "dataProvider": ["Museum"]},
                {"id": "/1/b", "edmIsShownBy": [f"{self.base}/img/eu2.png"], "title": ["EU two"],
                 "rights": ["http://creativecommons.org/publicdomain/mark/1.0/"], "dcCreator": ["Anon"]},
            ]
            return self._send(200, json.dumps({"items": items}).encode(), "application/json")
        return self._send(404, b"not found", "text/plain")


def start():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    H.base = base
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, base
