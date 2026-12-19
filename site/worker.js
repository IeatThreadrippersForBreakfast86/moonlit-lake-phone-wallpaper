const VIDEO_ASSET = "/assets/moonlit-lake-wallpaper-1080x2400.mp4";
const COVER_ASSET = "/assets/cover.jpg";
const VIDEO_FILENAME = "moonlit-lake-wallpaper-1080x2400.mp4";
const COVER_FILENAME = "moonlit-lake-cover.jpg";
const VIDEO_ROUTES = new Set(["/media/moonlit-lake-wallpaper-1080x2400.mp4", "/download/video"]);

function addSecurityHeaders(headers) {
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
  headers.set("X-Frame-Options", "SAMEORIGIN");
  headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  return headers;
}

function respond(response) {
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers: addSecurityHeaders(new Headers(response.headers)),
  });
}

function methodNotAllowed() {
  return new Response("Method not allowed", {
    status: 405,
    headers: addSecurityHeaders(new Headers({ Allow: "GET, HEAD" })),
  });
}

// Parse a single "bytes=" range. Returns { start, end }, "unsatisfiable", or null to ignore the header.
function parseRange(header, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim());
  if (!match) return null;

  const [, startText, endText] = match;
  if (startText === "" && endText === "") return null;

  if (startText === "") {
    const suffix = Number(endText);
    if (!Number.isSafeInteger(suffix) || suffix <= 0) return null;
    return { start: Math.max(0, size - suffix), end: size - 1 };
  }

  const start = Number(startText);
  const requestedEnd = endText === "" ? size - 1 : Number(endText);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(requestedEnd)) return null;
  if (start >= size) return "unsatisfiable";
  if (requestedEnd < start) return null;

  return { start, end: Math.min(requestedEnd, size - 1) };
}

// The asset binding does not report a file length, so read the asset once.
// The video is about 12 MB, which fits easily in Worker memory.
async function loadAsset(env, url, path) {
  const upstream = await env.ASSETS.fetch(
    new Request(new URL(path, url.origin), { method: "GET" }),
  );
  if (!upstream.ok || !upstream.body) return null;
  const bytes = await upstream.arrayBuffer();
  return {
    bytes,
    size: bytes.byteLength,
    etag: upstream.headers.get("ETag"),
  };
}

// Static assets ignore Range headers, so the video goes through this Worker.
// It answers byte ranges with 206 Partial Content (needed by Safari) and
// returns the whole file otherwise.
async function serveVideo(request, env, url, attachment) {
  if (request.method !== "GET" && request.method !== "HEAD") return methodNotAllowed();

  const asset = await loadAsset(env, url, VIDEO_ASSET);
  if (!asset) return respond(new Response("Video is not available.", { status: 502 }));

  const { bytes, size, etag } = asset;
  const headers = new Headers({
    "Content-Type": "video/mp4",
    "Accept-Ranges": "bytes",
    "Cache-Control": "public, max-age=86400",
  });
  if (etag) headers.set("ETag", etag);
  if (attachment) headers.set("Content-Disposition", `attachment; filename="${VIDEO_FILENAME}"`);
  addSecurityHeaders(headers);

  const rangeHeader = request.headers.get("Range");
  const range = rangeHeader ? parseRange(rangeHeader, size) : null;

  if (range === "unsatisfiable") {
    headers.set("Content-Range", `bytes */${size}`);
    headers.set("Content-Length", "0");
    return new Response(null, { status: 416, headers });
  }

  if (!range) {
    headers.set("Content-Length", String(size));
    return new Response(request.method === "HEAD" ? null : bytes, { status: 200, headers });
  }

  headers.set("Content-Range", `bytes ${range.start}-${range.end}/${size}`);
  headers.set("Content-Length", String(range.end - range.start + 1));
  const body =
    range.start === 0 && range.end === size - 1 ? bytes : bytes.slice(range.start, range.end + 1);
  return new Response(request.method === "HEAD" ? null : body, { status: 206, headers });
}

async function serveCover(request, env, url) {
  if (request.method !== "GET" && request.method !== "HEAD") return methodNotAllowed();

  const asset = await loadAsset(env, url, COVER_ASSET);
  if (!asset) return respond(new Response("Cover is not available.", { status: 502 }));

  const headers = new Headers({
    "Content-Type": "image/jpeg",
    "Content-Disposition": `attachment; filename="${COVER_FILENAME}"`,
    "Cache-Control": "public, max-age=86400",
    "Content-Length": String(asset.size),
  });
  if (asset.etag) headers.set("ETag", asset.etag);
  addSecurityHeaders(headers);

  return new Response(request.method === "HEAD" ? null : asset.bytes, { status: 200, headers });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (VIDEO_ROUTES.has(url.pathname)) {
      return serveVideo(request, env, url, url.pathname === "/download/video");
    }
    if (url.pathname === "/download/cover") {
      return serveCover(request, env, url);
    }

    return respond(await env.ASSETS.fetch(request));
  },
};
