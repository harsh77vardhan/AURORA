const byId = (id) => document.getElementById(id);
const title = byId("stage-title");
const description = byId("stage-description");
const notice = byId("notice");
const dropZone = byId("drop-zone");
const photoPreview = byId("photo");
const steps = [...document.querySelectorAll(".steps li")];

const MAX_BYTES = 10_000_000;
const MIN_EDGE = 480;
const SAMPLE_URL = new URL("../assets/sample-eye.webp", import.meta.url).href;
const stages = [
  {
    panel: byId("capture-stage"),
    title: "Add an eye photo",
    description: "Take a close-up of the front of one eye or choose a photo.",
  },
  {
    panel: byId("quality-stage"),
    title: "Check your photo",
    description: "Review the framing and make sure the front of the eye is visible.",
  },
  {
    panel: byId("result-stage"),
    title: "Screening preview",
    description: "See where a future research model would report its findings.",
  },
];

let selectedPhoto = null;
let selectionId = 0;

function setNotice(message, isError = false) {
  notice.textContent = message;
  notice.toggleAttribute("data-error", isError);
}

function showStage(index) {
  const stage = stages[index];

  for (const [position, step] of steps.entries()) {
    stages[position].panel.hidden = position !== index;
    step.toggleAttribute("data-complete", position < index);
    if (position === index) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  }

  setNotice("");
  title.textContent = stage.title;
  description.textContent = stage.description;
  title.focus();
}

function releasePhoto() {
  photoPreview.removeAttribute("src");
  if (selectedPhoto && !selectedPhoto.sample) URL.revokeObjectURL(selectedPhoto.url);
  selectedPhoto = null;
}

function reset() {
  selectionId += 1;
  releasePhoto();
  showStage(0);
}

async function validateFile(file) {
  if (file.size > MAX_BYTES) throw new Error("Choose a photo that is 10 MB or smaller.");

  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const jpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  const png = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
    .every((byte, index) => bytes[index] === byte);
  const decoder = new TextDecoder();
  const webp = decoder.decode(bytes.slice(0, 4)) === "RIFF" &&
    decoder.decode(bytes.slice(8, 12)) === "WEBP";

  if (!jpeg && !png && !webp) {
    throw new Error("Choose a JPG, PNG or WebP photo.");
  }
}

async function openPhoto(file) {
  const id = ++selectionId;
  const sample = !file;
  let url;

  setNotice(sample ? "Opening the sample photo…" : "Checking your photo…");

  try {
    if (file) await validateFile(file);
    if (id !== selectionId) return;

    url = sample ? SAMPLE_URL : URL.createObjectURL(file);
    const image = new Image();
    image.src = url;

    try {
      await image.decode();
    } catch {
      throw new Error(sample
        ? "The sample could not open. Try loading the page again."
        : "This photo could not be opened. Choose another image.");
    }

    if (id !== selectionId) return;

    releasePhoto();
    selectedPhoto = { url, sample };
    const { naturalWidth: width, naturalHeight: height } = image;
    const largeEnough = Math.min(width, height) >= MIN_EDGE;

    photoPreview.src = url;
    photoPreview.alt = sample ? "Synthetic close-up of an eye" : "Your selected photo";
    byId("photo-kind").textContent = sample ? "Synthetic sample" : "Your photo";
    byId("check-title").textContent = largeEnough ? "Meets image size requirement" : "Try a larger photo";
    byId("check-details").textContent = largeEnough
      ? `${width} × ${height} pixels. The file opened successfully.`
      : `${width} × ${height} pixels. Both sides need at least ${MIN_EDGE} pixels.`;
    byId("check-limits").textContent = "Check lighting, focus and eye visibility yourself.";
    byId("continue").disabled = !largeEnough;
    showStage(1);
  } catch (error) {
    if (id === selectionId) {
      setNotice(error.message || "The photo could not be read. Choose another image.", true);
      notice.scrollIntoView({ block: "nearest" });
    }
  } finally {
    if (file && url && selectedPhoto?.url !== url) URL.revokeObjectURL(url);
  }
}

for (const [buttonId, inputId] of [["choose", "file"], ["camera", "capture"]]) {
  const input = byId(inputId);
  byId(buttonId).addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const [file] = input.files;
    input.value = "";
    if (file) void openPhoto(file);
  });
}

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  dropZone.setAttribute("data-dragging", "");
});
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.removeAttribute("data-dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.removeAttribute("data-dragging");
  const files = event.dataTransfer.files;

  if (files.length === 1) {
    void openPhoto(files[0]);
  } else {
    selectionId += 1;
    setNotice("Drop one photo at a time.", true);
  }
});

byId("sample").addEventListener("click", () => void openPhoto());
byId("change").addEventListener("click", reset);
byId("restart").addEventListener("click", reset);
byId("back").addEventListener("click", () => showStage(1));
byId("continue").addEventListener("click", () => {
  const { sample } = selectedPhoto;
  byId("preview-kind").textContent = sample ? "Simulated output" : "Capture preview";
  byId("preview-title").textContent = sample ? "Further review suggested" : "Photo ready for review";
  byId("preview-description").textContent = sample
    ? "This scripted outcome shows how a screening report could flag a photo for professional review. It contains no clinical finding."
    : "Your photo passed the file and size checks. This demo produces no clinical finding.";
  showStage(2);
});

const installButton = byId("install");
const standalone = window.matchMedia("(display-mode: standalone)");
let installPrompt;

function syncInstallButton() {
  installButton.hidden = !window.isSecureContext || standalone.matches || navigator.standalone === true;
}

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
  syncInstallButton();
});
window.addEventListener("appinstalled", () => {
  installPrompt = null;
  installButton.hidden = true;
});
standalone.addEventListener("change", syncInstallButton);
installButton.addEventListener("click", async () => {
  const prompt = installPrompt;
  installPrompt = null;

  if (prompt) {
    try {
      await prompt.prompt();
      return;
    } catch {
      // The browser may have invalidated the prompt. Show manual instructions.
    }
  }

  byId("install-instructions").textContent =
    "Open your browser menu and look for Install app. In Safari on iPhone, use Share and choose Add to Home Screen.";
  byId("install-help").showModal();
});
syncInstallButton();

const connection = byId("connection");
function syncConnection() {
  if (!navigator.onLine) connection.textContent = "Offline";
  else connection.textContent = navigator.serviceWorker?.controller ? "Offline ready" : "";
}

window.addEventListener("online", syncConnection);
window.addEventListener("offline", syncConnection);

if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.addEventListener("controllerchange", syncConnection);
  navigator.serviceWorker.register("./sw.js").catch((error) => {
    console.warn("Aurora offline setup failed.", error);
  });
}
syncConnection();
