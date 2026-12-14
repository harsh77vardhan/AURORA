# AURORA guided eye check

A bilingual (`en` / `hi`), installable PWA frontend for AURORA’s smartphone anterior eye screening journey. The frontend uses HTML, CSS, and native JavaScript modules with zero npm/build dependencies and integrates with the AURORA FastAPI backend (`/api/v1/capabilities`, `/api/v1/screening`) while enforcing client-side urgent-symptom safety routing.

> **Important Safety & Research Notice:** AURORA is an anterior eye screening and referral-support research prototype — **NOT clinically validated and NOT a diagnostic medical device**. Urgent red-flag symptoms (sudden vision loss, strong pain, eye injury, or chemical splash) immediately bypass photo capture and ML inference in the browser, even when offline. When the backend is unreachable or returns `UNABLE_TO_ASSESS`, the UI never fabricates a low-risk result.

## Start the preview

From the repository root:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). By default, the frontend sends screening requests to `http://127.0.0.1:8000`. You can override the API base URL via `?api=http://127.0.0.1:8000` or `window.AURORA_CONFIG = { apiBaseUrl: "..." }`. To test from another device, use an HTTPS static host for the `frontend/` directory. A network IP served over plain HTTP will generally disable the PWA service worker and browser camera APIs. [Camera secure contexts](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) · [PWA install requirements](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Making_PWAs_installable)

## Try both journeys

- **Start eye check** walks through seven short questions (including chemical splash), deterministic red-flag escalation, camera or photo picker, manual photo review, live backend screening with upload progress (`0–100%`), report, and referral preview. You can switch between English and Hindi during a check, leave the photo out (resulting in `UNABLE_TO_ASSESS`), return home and resume, or clear the draft.
- **Explore sample results** includes three **FICTIONAL DEMO CASE** examples covering green, yellow, and red. The examples use fixed answers, a synthetic photo, and scripted next steps.
- **Offline** is available after an initial successful visit. The app shell, questions, deterministic urgent-symptom alerts, on-device photos, static reports, and fictional samples work offline. Live backend screening requires a server connection and displays **Server unavailable** with a **Retry** button if offline or unreachable.

The camera requests video only after **Open camera**. It stops its tracks on leaving the screen or during a camera switch. The picker accepts decodable JPEG, PNG, and WebP images up to 10 MB. Photo review checks successful decoding and asks users to confirm what they can see before uploading to the backend quality and safety gates.

## Code and verification

| File | Role |
| --- | --- |
| `index.html` | Static app shell, language controls, footer, dialog |
| `src/styles.css` | Visual tokens, components, responsive and reduced-motion rules |
| `src/config.js` | API base URL (`?api=` / `window.AURORA_CONFIG`), timeout, and upload size limits |
| `src/api.js` | `checkCapabilities` (`GET /api/v1/capabilities`) and `submitScreening` (`POST /api/v1/screening` with `XMLHttpRequest` upload progress) |
| `src/safety.js` | Deterministic offline red-flag symptom evaluation (`evaluateUrgentSymptoms`, `getUrgentTriggers`) |
| `src/content.js` | English and Hindi copy, 7-question inventory, and fictional demo cases |
| `src/views.js` | Shared controls, upload progress, `UNABLE_TO_ASSESS`, urgent bypass, and journey rendering |
| `src/app.js` | Session state, navigation, safety bypass, backend submission, camera lifecycle, installation |
| `src/photo.js` | File verification, local image decoding, and frame capture |
| `src/question-audio.js` | Opt-in offline questionnaire narration controller (`0.85x` pitch-preserving toggle) with graceful fallback when a question has no bundled MP3 |
| `assets/audio/{en,hi}/*.mp3` | Twelve pre-recorded 80 kbps mono English and Hindi question narration clips |
| `manifest.webmanifest`, `sw.js` | Install metadata and offline allowlist (`aurora-shell:*:7`, never caches `/api/` calls) |

```sh
for script in frontend/src/*.js frontend/sw.js; do node --check "$script" || exit; done
python3 -m json.tool frontend/manifest.webmanifest
```

Increase the cache version in `sw.js` when a precached file changes. An open tab can keep an older worker running. Close the old app tabs and reopen the preview to let the new worker take over. Photos, answers, and reports stay in memory and are outside the precache.

The general urgent eye care copy is based on [NHS vision loss](https://www.nhs.uk/conditions/vision-loss/) and [NHS eye injuries](https://www.nhs.uk/conditions/Eye-injuries/) guidance. See the [repository handoff](../context.md) for research and integration context.

## Questionnaire narration and report tools

Select **Read questions aloud** during any question. It reads the prompt, selection instructions, and all choices in the active language. **Replay** repeats the question. Press the toggle again to stop. Audio follows Back, Continue, and language changes while enabled. Leaving the questions or hiding the tab stops narration. The twelve bundled 80 kbps mono recordings were prepared from fixed public questionnaire text using Google Translate speech in Hindi and English. Each question, instruction, and choice was rendered separately, joined with a 0.4-second pause, and normalized to a consistent listening volume. Select **Slower voice** for pitch-preserving playback at 85% speed. Update the matching recordings whenever those strings change. No speech service, microphone access, or runtime synthesis dependency is involved.

A personal report offers **Edit answers** to revise the questionnaire while keeping the reviewed photo status. **Save text report** downloads a local UTF-8 file in the current language. It includes symptom answers and photo status, omits the image, and identifies fictional cases. Clearing the tab does not delete a file the user has explicitly downloaded.
