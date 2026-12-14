// Increment this version whenever a precached file changes.
const scope = self.registration.scope;
const CACHE_PREFIX = `aurora-shell:${scope}:`;
const CACHE = `${CACHE_PREFIX}7`;
const entry = new URL("./", scope).href;
const index = new URL("./index.html", scope).href;
const shell = new Set([
  "./index.html",
  "./manifest.webmanifest",
  "./src/styles.css",
  "./src/config.js",
  "./src/api.js",
  "./src/safety.js",
  "./src/app.js",
  "./src/content.js",
  "./src/photo.js",
  "./src/question-audio.js",
  ...["en", "hi"].flatMap((language) =>
    ["eye", "symptoms", "duration", "pain", "vision", "injury"].map((id) =>
      `./assets/audio/${language}/${id}.mp3`)),
  "./src/views.js",
  "./assets/icons.svg",
  "./assets/icon-192.png",
  "./assets/icon-512.png",
  "./assets/sample-eye.webp",
].map((path) => new URL(path, scope).href));

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll([...shell].map(url => new Request(url, { cache: "reload" })))));
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const oldVersions = (await caches.keys())
      .filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE);
    await Promise.all(oldVersions.map((key) => caches.delete(key)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;

  const url = new URL(event.request.url);
  if (url.pathname.startsWith("/api/")) return;
  url.search = "";
  const key = event.request.mode === "navigate" && url.href === entry ? index : url.href;
  // Serve only enumerated public assets. User photos and API responses never enter Cache Storage.
  if (!shell.has(key)) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const cached = await cache.match(key);
    if (!cached) return fetch(event.request);
    const range = event.request.headers.get("range");
    if (!range || !key.endsWith(".mp3")) return cached;

    // Mobile media players may request only a slice of a cached recording.
    const bytes = await cached.arrayBuffer();
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    let start = 0;
    let end = bytes.byteLength - 1;
    if (match && match[1]) {
      start = Number(match[1]);
      if (match[2]) end = Math.min(end, Number(match[2]));
    } else if (match && match[2]) {
      start = Math.max(0, bytes.byteLength - Number(match[2]));
    } else {
      return new Response(bytes, { headers: cached.headers });
    }
    if (start > end) {
      return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${bytes.byteLength}` } });
    }
    return new Response(bytes.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Type": "audio/mpeg",
        "Accept-Ranges": "bytes",
        "Content-Range": `bytes ${start}-${end}/${bytes.byteLength}`,
        "Content-Length": String(end - start + 1),
      },
    });
  })());
});
