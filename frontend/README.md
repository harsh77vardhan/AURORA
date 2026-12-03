# Aurora PWA

A static demo of Aurora’s smartphone anterior eye screening workflow. The interface runs in the browser with zero third-party runtime dependencies.

## Run locally

From the repository root, with Python 3 available:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). For a demo on another device, serve the contents of this folder from an HTTPS static host. HTTPS and loopback origins support the service worker and app installation. [PWA install requirements](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Making_PWAs_installable)

## Judge walkthrough

1. Select **Try sample scan**. Aurora loads the included synthetic eye photo.
2. Show **Quality check**. It reports the decoded size and reminds the presenter to assess lighting, focus, and framing visually.
3. Select **View preview** to show the clearly labeled scripted review outcome.
4. Select **Start over** to demonstrate camera capture, file selection, or drag and drop. Personal images receive a capture preview after passing the format and size checks.
5. Once the footer says **Offline ready**, turn off network access and reload. The sample demo remains available. Use **Install app** or the browser’s install menu on supported devices.

The browser accepts decodable JPEG, PNG, and WebP files up to 10 MB with a minimum 480-pixel shortest edge. Camera capture uses the browser’s native picker. Desktop, device, and browser behavior can vary. Photos remain in memory for the current tab and are released when replaced or reset.

## Working on the app

- `index.html` contains the screen structure and copy.
- `src/styles.css` contains the layout and visual styles.
- `src/app.js` handles capture, file validation, the sample, and installation.
- `manifest.webmanifest` declares app metadata and icons.
- `sw.js` caches a fixed list of public UI files. Bump its cache version after changes to those files. Close tabs controlled by a previous worker before reopening to see a new version, or use DevTools’ **Update on reload** while developing.
- `assets/` contains the generated synthetic sample, original Aurora icon PNGs, and line icons.

Optional syntax and JSON checks from the repo root:

```sh
node --check frontend/src/app.js
node --check frontend/sw.js
python3 -m json.tool frontend/manifest.webmanifest
```

See the [repository handoff](../context.md) for project scope, data boundaries, and integration plans.
