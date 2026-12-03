// Increment this version whenever a precached file changes.
const scope = self.registration.scope;
const CACHE_PREFIX = `aurora-shell:${scope}:`;
const CACHE = `${CACHE_PREFIX}4`;
const entry = new URL("./", scope).href;
const index = new URL("./index.html", scope).href;
const shell = new Set([
  "./index.html",
  "./manifest.webmanifest",
  "./src/styles.css",
  "./src/app.js",
  "./src/content.js",
  "./src/photo.js",
  "./src/views.js",
  "./assets/icons.svg",
  "./assets/icon-192.png",
  "./assets/icon-512.png",
  "./assets/sample-eye.webp",
].map((path) => new URL(path, scope).href));

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll([...shell])));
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
  url.search = "";
  const key = event.request.mode === "navigate" && url.href === entry ? index : url.href;
  // Serve only enumerated public assets. User photos never enter Cache Storage.
  if (!shell.has(key)) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    return (await cache.match(key)) || fetch(event.request);
  })());
});
