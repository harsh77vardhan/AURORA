import { submitScreening } from "./api.js";
import { getConfig } from "./config.js";
import { copy, questions, scenarios } from "./content.js";
import { captureFrame, openPhoto, SAMPLE_URL, startCamera, stopCamera, verifyImage } from "./photo.js";
import { evaluateUrgentSymptoms, getUrgentTriggers } from "./safety.js";
import { renderDialog, renderScreen } from "./views.js";

import { createQuestionAudio } from "./question-audio.js";

const config = getConfig();
const audio = createQuestionAudio();
const app = document.getElementById("app");
const dialog = document.getElementById("info");
const connection = document.getElementById("connection");
const installButton = document.getElementById("install");
const standalone = window.matchMedia("(display-mode: standalone)");
const personalScreens = new Set(["questions", "capture", "review", "prepare", "result", "report", "referral"]);
const newScreening = () => ({ status: "idle", progress: 0, result: null, error: null });
const newDraft = () => ({
  screen: null,
  question: 0,
  editing: null,
  answers: {},
  photo: null,
  photoBlob: null,
  reviewed: false,
  urgentBypass: false,
  urgentTriggers: [],
  screening: newScreening(),
});
const state = {
  locale: "en",
  screen: "home",
  sample: null,
  draft: newDraft(),
  camera: { stream: null, pending: false, facing: "user", mirrored: true },
  notice: null,
};

let operation = 0;
let installPrompt;
let installing = false;

function words() {
  return copy[state.locale];
}

function localize(pair) {
  return pair[state.locale === "en" ? 0 : 1];
}

function syncChrome() {
  const t = words();
  document.documentElement.lang = state.locale;
  document.title = t.pageTitle;
  document.querySelector(".brand").setAttribute("aria-label", t.home);
  document.querySelector(".locale").setAttribute("aria-label", t.language);
  for (const element of document.querySelectorAll("[data-copy]")) {
    element.textContent = t[element.dataset.copy];
  }
  for (const button of document.querySelectorAll('[data-action="language"]')) {
    button.setAttribute("aria-pressed", button.dataset.id === state.locale);
  }
  document.querySelector(".footer-actions [data-id=privacy]").hidden = state.screen === "home";
  document.querySelector('[data-id="clear"]').hidden = !state.draft.screen;
  syncConnection();
}

function render({ focus = false } = {}) {
  syncChrome();
  app.dataset.screen = state.screen;
  app.innerHTML = renderScreen(state, words(), localize);
  if (state.camera.stream) attachCamera();

  if (focus) {
    app.firstElementChild.classList.add("screen-enter");
    window.scrollTo(0, 0);
    document.getElementById("screen-title").focus({ preventScroll: true });
  }
}

function releaseCamera() {
  stopCamera(state.camera.stream);
  state.camera.stream = null;
  state.camera.pending = false;
  const video = document.getElementById("camera-video");
  if (video) video.srcObject = null;
}

function releasePhoto() {
  if (state.draft.photo) URL.revokeObjectURL(state.draft.photo);
  state.draft.photo = null;
  state.draft.photoBlob = null;
  state.draft.reviewed = false;
  state.draft.screening = newScreening();
}

function readQuestion() {
  const t = words();
  audio.play(state.locale, questions[state.draft.question].id, t.audioError, t.missingAudioNote);
}

function show(screen) {
  if (screen !== "questions") audio.disable();
  operation += 1;
  releaseCamera();
  state.notice = null;
  state.screen = screen;
  if (screen === "home" || screen === "samples") state.sample = null;
  if (!state.sample && personalScreens.has(screen)) state.draft.screen = screen;
  render({ focus: true });
  if (screen === "questions") readQuestion();
}

function setNotice(key, error = false) {
  state.notice = key ? { key, error } : null;
  const element = document.getElementById("capture-notice");
  if (element) {
    element.textContent = key ? words()[key] : "";
    element.classList.toggle("notice-error", error);
  }
}

function setFormError(key) {
  document.getElementById("form-error").textContent = key ? words()[key] : "";
}

function attachCamera() {
  const video = document.getElementById("camera-video");
  if (!video) return;

  const stream = state.camera.stream;
  const shutter = app.querySelector('[data-action="take-photo"]');
  video.addEventListener("playing", () => {
    if (!video.isConnected || stream !== state.camera.stream) return;
    shutter.disabled = false;
    if (state.notice?.key === "cameraConnecting") setNotice(null);
  }, { once: true });
  video.srcObject = stream;
  void video.play().catch(() => {
    if (video.isConnected && stream === state.camera.stream) cameraFailed("cameraMissing");
  });
}

function cameraFailed(key) {
  releaseCamera();
  state.notice = { key, error: true };
  render();
  app.querySelector('[data-action="camera"]').focus({ preventScroll: true });
}

async function openCamera(facing = state.camera.facing) {
  const id = ++operation;
  releaseCamera();

  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    cameraFailed("cameraUnsupported");
    return;
  }

  state.camera.pending = true;
  state.notice = { key: "cameraRequest" };
  render();

  try {
    const stream = await startCamera(facing);
    if (id !== operation) {
      stopCamera(stream);
      return;
    }

    state.camera.pending = false;
    state.camera.stream = stream;
    state.camera.facing = facing;
    const track = stream.getVideoTracks()[0];
    state.camera.mirrored = (track.getSettings().facingMode || facing) === "user";
    state.notice = { key: "cameraConnecting" };
    track.addEventListener("ended", () => {
      if (state.camera.stream === stream) cameraFailed("cameraEnded");
    }, { once: true });
    render();
  } catch (error) {
    if (id !== operation) return;
    const denied = error.name === "NotAllowedError" || error.name === "SecurityError";
    cameraFailed(denied ? "cameraDenied" : "cameraMissing");
  }
}

async function loadPhoto(file, id) {
  setNotice("fileReading");
  let url;

  try {
    url = await openPhoto(file);
    if (id !== operation) {
      URL.revokeObjectURL(url);
      return;
    }

    releasePhoto();
    state.draft.photo = url;
    state.draft.photoBlob = file;
    show("review");
  } catch (error) {
    if (id !== operation) return;
    setNotice(words()[error.message] ? error.message : "fileDecode", true);
    app.querySelector('[data-action="pick-file"]').focus({ preventScroll: true });
  }
}

function pickFile(file) {
  const id = ++operation;
  if (state.camera.pending) {
    releaseCamera();
    render();
  }
  void loadPhoto(file, id);
}

async function takePhoto() {
  const video = document.getElementById("camera-video");
  const id = ++operation;
  try {
    const file = await captureFrame(video);
    if (id === operation) await loadPhoto(file, id);
  } catch {
    if (id === operation) setNotice("cameraCaptureError", true);
  }
}

async function chooseSample(id) {
  if (!Object.hasOwn(scenarios, id)) return;

  const current = ++operation;
  state.notice = { key: "fileReading" };
  render();

  try {
    await verifyImage(SAMPLE_URL, "sampleError");
    if (current !== operation) return;
    state.sample = id;
    show("prepare");
  } catch {
    if (current !== operation) return;
    state.notice = { key: "sampleError", error: true };
    render();
    app.querySelector(`[data-action="scenario"][data-id="${id}"]`).focus({ preventScroll: true });
  }
}

function previousQuestion() {
  if (state.draft.question === 0) {
    const target = state.draft.editing ? "report" : "home";
    if (state.draft.editing) state.draft.answers = state.draft.editing;
    state.draft.editing = null;
    show(target);
    return;
  }
  state.draft.question -= 1;
  show("questions");
}

function continueQuestion(form) {
  const question = questions[state.draft.question];
  const answers = new FormData(form).getAll("answer");
  if (!answers.length) {
    setFormError("chooseAnswer");
    form.elements.answer[0].focus();
    return;
  }

  state.draft.answers[question.id] = question.multiple ? answers : answers[0];
  state.draft.screening = newScreening();

  if (evaluateUrgentSymptoms(state.draft.answers)) {
    state.draft.urgentBypass = true;
    state.draft.urgentTriggers = getUrgentTriggers(state.draft.answers);
    state.draft.editing = null;
    show("result");
    return;
  }

  state.draft.urgentBypass = false;
  state.draft.urgentTriggers = [];

  if (state.draft.question === questions.length - 1) {
    const target = state.draft.editing ? "report" : "capture";
    state.draft.editing = null;
    show(target);
  } else {
    state.draft.question += 1;
    show("questions");
  }
}

function questionChange(input) {
  const question = questions[state.draft.question];
  const options = [...input.form.querySelectorAll('input[name="answer"]')];
  if (question.multiple && input.checked) {
    // “None of these” is mutually exclusive with the other checkboxes.
    for (const option of options) {
      if (option !== input && (option.value === "none" || input.value === "none")) {
        option.checked = false;
      }
    }
  }

  const selected = options.filter((option) => option.checked).map((option) => option.value);
  state.draft.answers[question.id] = question.multiple ? selected : selected[0];
  setFormError(null);
}

function updateUploadProgressDom(percent) {
  if (state.screen !== "prepare") return;
  const bar = app.querySelector(".upload-progress progress");
  const label = app.querySelector(".upload-progress-label");
  if (bar) bar.value = percent;
  if (label) {
    const t = words();
    const hasPhoto = Boolean(state.draft.photoBlob || state.draft.photo);
    label.textContent = hasPhoto && percent < 100
      ? t.uploadProgress.replace("{percent}", percent)
      : t.analyzing;
  }
}

async function startPersonalScreening() {
  if (state.sample) {
    show("result");
    return;
  }
  if (state.draft.urgentBypass || evaluateUrgentSymptoms(state.draft.answers)) {
    state.draft.urgentBypass = true;
    state.draft.urgentTriggers = getUrgentTriggers(state.draft.answers);
    show("result");
    return;
  }

  if (!navigator.onLine) {
    state.draft.screening = { status: "error", progress: 0, result: null, error: { kind: "offline" } };
    show("result");
    return;
  }

  state.draft.screening = { status: "submitting", progress: 0, result: null, error: null };
  show("prepare");
  const id = operation;

  try {
    const result = await submitScreening({
      baseUrl: config.apiBaseUrl,
      timeoutMs: config.requestTimeoutMs,
      locale: state.locale,
      symptoms: state.draft.answers,
      photoBlob: state.draft.photoBlob,
      onProgress: (percent) => {
        if (id !== operation) return;
        state.draft.screening.progress = percent;
        updateUploadProgressDom(percent);
      },
    });
    if (id !== operation) return;
    state.draft.screening = { status: "success", progress: 100, result, error: null };
    show("result");
  } catch (error) {
    if (id !== operation) return;
    state.draft.screening = {
      status: "error",
      progress: 0,
      result: null,
      error: {
        kind: navigator.onLine ? (error?.kind || "network") : "offline",
        message: error?.message || "",
        status: error?.status || 0,
      },
    };
    show("result");
  }
}

function continueReview(form) {
  if (!form.elements.visible.checked) {
    setFormError("confirmVisual");
    form.elements.visible.focus();
    return;
  }

  state.draft.reviewed = true;
  void startPersonalScreening();
}

function clearCheck() {
  dialog.close();
  releasePhoto();
  state.draft = newDraft();
  state.camera.facing = "user";
  show("home");
}

function showDialog(key) {
  audio.disable();
  dialog.innerHTML = renderDialog(key, words());
  dialog.showModal();
}

function syncConnection() {
  connection.hidden = navigator.onLine;
  connection.textContent = navigator.onLine ? "" : words().connection;
}

function syncInstall() {
  installButton.hidden = installing || !window.isSecureContext || standalone.matches || navigator.standalone === true;
}

async function install() {
  const prompt = installPrompt;
  installPrompt = null;
  if (prompt) {
    installing = true;
    syncInstall();
    try {
      await prompt.prompt();
      return;
    } catch {
      // A browser may invalidate its prompt after it was offered.
    } finally {
      installing = false;
      syncInstall();
    }
  }
  showDialog("install");
}

function saveReport() {
  const report = document.querySelector(".report-body");
  if (!report || state.screen !== "report") return;
  const lines = [document.getElementById("screen-title").textContent, ""];
  if (state.sample) lines.push(words().simulated, "");
  if (state.draft.urgentBypass) lines.push(words().urgentBypassBanner, "");
  for (const section of report.querySelectorAll(".report-section")) {
    lines.push(section.querySelector("h2").textContent);
    for (const row of section.querySelectorAll("dl > div")) {
      lines.push(row.querySelector("dt").textContent + " — " + row.querySelector("dd").textContent);
    }
    for (const item of section.querySelectorAll(".label, p")) lines.push(item.textContent.trim());
    lines.push("");
  }
  lines.push(words().footer);
  const file = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = `aurora-${state.sample ? "sample-" : ""}report-${state.locale}.txt`;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30000);
}

const handlers = {
  "save-report": saveReport,
  "edit-answers": () => {
    state.draft.editing = { ...state.draft.answers };
    state.draft.question = 0;
    show("questions");
  },
  "audio-toggle": () => {
    const t = words();
    audio.toggle(state.locale, questions[state.draft.question].id, t.audioError, t.missingAudioNote);
  },
  "audio-speed": audio.changeSpeed,
  "audio-replay": readQuestion,
  home: () => show("home"),
  language: (id) => {
    if (!Object.hasOwn(copy, id) || id === state.locale) return;
    state.locale = id;
    render();
    if (state.screen === "questions") readQuestion();
  },
  start: () => show(state.draft.screen ?? "questions"),
  samples: () => show("samples"),
  scenario: chooseSample,
  "question-back": previousQuestion,
  "capture-back": () => show("questions"),
  camera: () => openCamera(),
  "switch-camera": () => openCamera(state.camera.facing === "user" ? "environment" : "user"),
  "take-photo": takePhoto,
  "pick-file": () => document.getElementById("photo-file").click(),
  retake: () => {
    releasePhoto();
    show("capture");
  },
  "skip-photo": () => {
    releasePhoto();
    void startPersonalScreening();
  },
  "prepare-back": () => show(state.sample ? "samples" : state.draft.photo ? "review" : "capture"),
  "retry-screening": () => {
    void startPersonalScreening();
  },
  prepare: () => show("prepare"),
  result: () => show("result"),
  report: () => show("report"),
  referral: () => show("referral"),
  dialog: showDialog,
  "close-dialog": () => dialog.close(),
  "clear-check": clearCheck,
  install,
};

document.addEventListener("click", (event) => {
  const control = event.target.closest("[data-action]");
  if (!control) return;
  event.preventDefault();
  void handlers[control.dataset.action](control.dataset.id);
});

app.addEventListener("change", (event) => {
  const input = event.target;
  if (input.name === "answer") questionChange(input);
  if (input.name === "visible") {
    state.draft.reviewed = input.checked;
    setFormError(null);
  }
  if (input.id === "photo-file") {
    const [file] = input.files;
    input.value = "";
    if (file) pickFile(file);
  }
});

app.addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.target;
  if (form.dataset.form === "question") continueQuestion(form);
  if (form.dataset.form === "review") continueReview(form);
});

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
});
window.addEventListener("appinstalled", () => {
  installPrompt = null;
  installButton.hidden = true;
});
standalone.addEventListener("change", syncInstall);
window.addEventListener("online", syncConnection);
window.addEventListener("offline", syncConnection);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) audio.disable();
});
window.addEventListener("pagehide", () => {
  audio.disable();
  operation += 1;
  releaseCamera();
});
window.addEventListener("pageshow", (event) => {
  if (event.persisted) {
    state.notice = null;
    render();
  }
});

if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("./sw.js").catch((error) => {
    console.warn("AURORA offline setup failed.", error);
  });
}

syncInstall();
render();
