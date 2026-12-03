# AURORA guided eye check

A bilingual, installable research preview of AURORA’s smartphone anterior eye screening journey. The frontend uses HTML, CSS, and native JavaScript modules. It has one static entry point and no dependency install or build step.

## Start the preview

From the repository root:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). To test from another device, use an HTTPS static host for the `frontend/` directory. A network IP served over plain HTTP will generally disable the PWA service worker and browser camera APIs. [Camera secure contexts](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) · [PWA install requirements](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Making_PWAs_installable)

## Try both journeys

- **Start eye check** walks through six short questions, camera or photo picker, manual photo review, summary, report, and referral preview. You can switch between English and Hindi during a check, leave the photo out, return home and resume, or clear the draft.
- **Explore sample results** includes three fictional cases covering green, yellow, and red. The examples use fixed answers, a synthetic photo, and scripted next steps. Personal answers or photos never trigger a risk band.
- **Offline** is available after an initial successful visit. The app shell, questions, on-device photos, static reports, and samples are available from the browser. The prototype has no screening or booking service.

The camera requests video only after **Open camera**. It stops its tracks on leaving the screen or during a camera switch. The picker accepts decodable JPEG, PNG, and WebP images up to 10 MB. Photo review checks successful decoding and asks users to confirm what they can see. Dimensions never determine photographic usability or disease risk.

## Code and verification

| File | Role |
| --- | --- |
| `index.html` | Static app shell, language controls, footer, dialog |
| `src/styles.css` | Visual tokens, components, responsive and reduced-motion rules |
| `src/content.js` | English and Hindi copy, questions, and fictional cases |
| `src/views.js` | Shared controls and journey rendering |
| `src/app.js` | Session state, navigation, camera lifecycle, installation |
| `src/photo.js` | File verification, local image decoding, and frame capture |
| `manifest.webmanifest`, `sw.js` | Install metadata and offline allowlist |

```sh
for script in frontend/src/*.js frontend/sw.js; do node --check "$script" || exit; done
python3 -m json.tool frontend/manifest.webmanifest
```

Increase the cache version in `sw.js` when a precached file changes. An open tab can keep an older worker running. Close the old app tabs and reopen the preview to let the new worker take over. Photos, answers, and reports stay in memory and are outside the precache.

The general urgent eye care copy is based on [NHS vision loss](https://www.nhs.uk/conditions/vision-loss/) and [NHS eye injuries](https://www.nhs.uk/conditions/Eye-injuries/) guidance. See the [repository handoff](../context.md) for research and integration context.
