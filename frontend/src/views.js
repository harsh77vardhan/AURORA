import { questions, scenarios } from "./content.js";
import { SAMPLE_URL } from "./photo.js";

// Views interpolate only application copy, fixed IDs and paths, browser-created blob URLs, and escaped backend strings.
function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function icon(name, className = "") {
  return `<svg class="icon ${className}" aria-hidden="true"><use href="./assets/icons.svg#${name}"></use></svg>`;
}

const stepIcons = ["list", "camera", "file"];
const frame = '<span class="frame" aria-hidden="true"><i></i><i></i><i></i><i></i></span>';

function button(label, action, { tone = "secondary", symbol, after, id, disabled = false } = {}) {
  return `<button type="button" class="button button-${tone}" data-action="${action}" ${id ? `data-id="${id}"` : ""} ${disabled ? "disabled" : ""}>
    ${symbol ? icon(symbol) : ""}<span>${label}</span>${after ? icon(after) : ""}
  </button>`;
}

function heading(title, text, label = "") {
  return `<div class="screen-heading">
    ${label ? `<p class="eyebrow">${label}</p>` : ""}
    <h1 id="screen-title" tabindex="-1">${title}</h1>
    ${text ? `<p class="description">${text}</p>` : ""}
  </div>`;
}

function infoBox(title, text, symbol, extra = "") {
  return `<div class="info-box">${icon(symbol)}<div><strong>${title}</strong><p>${text}</p>${extra}</div></div>`;
}

function sampleTag(t) {
  return `<span class="label label-lavender">${t.simulated}</span>`;
}

function photoFigure(t) {
  return `<figure class="welcome-visual">
    <div class="welcome-photo">
      <img src="${SAMPLE_URL}" width="1440" height="720" alt="${t.sampleAlt}" fetchpriority="high">
      ${frame}
    </div>
    <figcaption><strong>${t.frameLabel}</strong><span class="visual-sample">${t.samplePhoto}</span></figcaption>
  </figure>`;
}

function welcome(state, t) {
  const hasDraft = Boolean(state.draft.screen);
  return `<section class="welcome" aria-labelledby="screen-title">
    <div class="welcome-copy">
      <span class="label label-lavender">${icon("eye")}${t.preview}</span>
      <h1 id="screen-title" tabindex="-1">${t.heroTitle}</h1>
      <p>${t.heroIntro}</p>
      <div class="actions welcome-actions">
        ${button(hasDraft ? t.resume : t.start, "start", { tone: "primary", after: "forward" })}
        ${button(t.seeSamples, "samples", { tone: "secondary" })}
      </div>
    </div>
    ${photoFigure(t)}
  </section>
  <section class="how" aria-labelledby="how-title">
    <h2 id="how-title">${t.how}</h2>
    <ol class="home-steps">
      ${t.stepTitles.map((title, index) => `<li>
        <span class="tile ${index === 2 ? "tile-lavender" : ""}">${icon(stepIcons[index])}</span>
        <div><h3>${title}</h3><p>${t.stepDetails[index]}</p></div>
      </li>`).join("")}
    </ol>
  </section>
  <aside class="privacy-strip">
    <span class="tile">${icon("shield")}</span>
    <div><h2>${t.privacyTitle}</h2><p>${t.privacyIntro}</p></div>
    <button class="text-button" type="button" data-action="dialog" data-id="privacy">${t.privacy}</button>
  </aside>`;
}

function rail(t, current) {
  return `<nav class="rail" aria-label="${t.stepsLabel}">
    <ol>${t.stepTitles.map((title, index) => `<li ${current === index ? 'aria-current="step"' : ""} ${index < current ? "data-complete" : ""}>
      <span class="rail-dot" aria-hidden="true">${index < current ? icon("check") : index + 1}</span><span>${title}</span>
    </li>`).join("")}</ol>
  </nav>`;
}

function urgent(t) {
  return infoBox(t.urgentTitle, t.urgentNote, "alert", `<p class="urgent-subnote">${t.careSource}</p>`);
}

function tips(t) {
  return `<aside class="side-notes"><h2>${t.captureGuide}</h2>
    <ul class="line-list">
      ${t.captureTips.map((text, index) => `<li>${icon(["sun", "eye", "focus"][index])}<span>${text}</span></li>`).join("")}
    </ul>
  </aside>`;
}

function layout(t, current, content, aside = "") {
  return `<div class="journey">${rail(t, current)}
    <section class="screen" aria-labelledby="screen-title">${content}</section>
    ${aside}
  </div>`;
}

function actions(...items) {
  return `<div class="actions journey-actions">${items.join("")}</div>`;
}

function questionView(state, t, loc) {
  const question = questions[state.draft.question];
  const selected = state.draft.answers[question.id];
  const progress = t.questionProgress.replace("{current}", state.draft.question + 1).replace("{total}", questions.length);
  const options = Object.entries(question.choices).map(([id, label]) => {
    const checked = question.multiple ? selected?.includes(id) : selected === id;
    return `<label class="choice">
      <input type="${question.multiple ? "checkbox" : "radio"}" name="answer" value="${id}" ${checked ? "checked" : ""}>
      <span>${loc(label)}</span>
    </label>`;
  }).join("");
  return layout(t, 0, `
    <div class="question-progress">
      <div class="question-tools"><p class="eyebrow">${progress}</p>

      </div>
      <p id="audio-status" role="status" class="notice notice-error"></p>
      <progress max="${questions.length}" value="${state.draft.question + 1}" aria-label="${progress}"></progress>
    </div>
    ${heading(loc(question.title), question.multiple ? t.pickMany : t.pickOne)}
        <div class="sound-controls">
          <button type="button" class="sound-button" data-action="audio-toggle" aria-pressed="false">${icon("sound")}${t.audioGuide}<span class="voice-state" aria-hidden="true" data-on="${t.audioOn}" data-off="${t.audioOff}">${t.audioOff}</span></button>
          <button type="button" class="sound-button" data-action="audio-speed" hidden aria-pressed="false">${t.slower}</button>
          <button type="button" class="text-button" data-action="audio-replay" hidden>${t.replay}</button>
        </div>
    <form data-form="question" novalidate>
      <fieldset aria-labelledby="screen-title" aria-describedby="form-error">
        <legend class="sr-only">${loc(question.title)}</legend>
        <div class="choices">${options}</div>
      </fieldset>
      <p class="notice notice-error" id="form-error" role="status"></p>
      <div class="actions journey-actions">
        ${button(t.back, "question-back", { symbol: "back" })}
        <button type="submit" class="button button-primary"><span>${t.continue}</span>${icon("forward")}</button>
      </div>
    </form>
  `, `<aside class="side-notes side-safety">${urgent(t)}</aside>`);
}

function captureView(state, t) {
  const live = Boolean(state.camera.stream);
  const waiting = state.camera.pending;
  return layout(t, 1, `
    ${heading(t.captureTitle, t.captureIntro)}
    <div class="camera-window" aria-label="${t.cameraReady}">
      ${live
        ? `<video id="camera-video" autoplay muted playsinline ${state.camera.mirrored ? 'class="mirrored"' : ""}></video>`
        : `<span class="camera-target">${icon("eye")}</span>`}
      ${frame}
      <span class="camera-hint">${t.cameraPlaceholder}</span>
    </div>
    <p id="capture-notice" class="notice ${state.notice?.error ? "notice-error" : ""}" role="status">${state.notice ? t[state.notice.key] : ""}</p>
    <div class="actions capture-actions">
      ${live
        ? button(t.takePhoto, "take-photo", { tone: "primary", symbol: "camera", disabled: true })
        : button(t.enableCamera, "camera", { tone: "primary", symbol: "camera", disabled: waiting })}
      ${button(t.upload, "pick-file", { symbol: "photo" })}
      ${live ? button(t.switchCamera, "switch-camera", { symbol: "switch" }) : ""}
    </div>
    <input id="photo-file" type="file" accept="image/jpeg,image/png,image/webp" hidden>
    <p class="fine-print">${t.photoFormats}</p>
    ${actions(button(t.back, "capture-back", { symbol: "back" }), button(t.skipPhoto, "skip-photo", { tone: "quiet" }))}
  `, tips(t));
}

function reviewView(state, t) {
  return layout(t, 1, `
    ${heading(t.reviewTitle, t.reviewIntro)}
    <div class="review-image"><img src="${state.draft.photo}" alt="${t.selectedAlt}"></div>
    <form data-form="review" novalidate>
      <label class="choice review-choice">
        <input name="visible" type="checkbox" ${state.draft.reviewed ? "checked" : ""}>
        <span>${t.visualCheck}</span>
      </label>
      <p class="notice notice-error" id="form-error" role="status"></p>
      <div class="actions journey-actions">
        ${button(t.retake, "retake", { symbol: "camera" })}
        <button type="submit" class="button button-primary"><span>${t.usePhoto}</span>${icon("forward")}</button>
      </div>
    </form>
  `, tips(t));
}

function samplesView(state, t, loc) {
  return `<section class="screen standalone" aria-labelledby="screen-title">
    ${heading(t.samplesTitle, t.samplesIntro, t.preview)}
    <div class="scenario-list">
      ${Object.entries(scenarios).map(([id, sample]) => `<button class="scenario band-${id}" type="button" data-action="scenario" data-id="${id}">
        <span class="signal">${icon(sample.icon)}</span>
        <span class="scenario-copy"><span class="band-name">${loc(sample.label)}</span><strong>${loc(sample.title)}</strong><span>${loc(sample.detail)}</span></span>
        ${icon("forward", "scenario-arrow")}
      </button>`).join("")}
    </div>
    <p class="notice ${state.notice?.error ? "notice-error" : ""}" role="status">${state.notice ? t[state.notice.key] : ""}</p>
    ${actions(button(t.back, "home", { symbol: "back" }))}
  </section>`;
}

function photoStatus(state, t) {
  if (state.sample) return t.photoSynthetic;
  return state.draft.photo && state.draft.reviewed ? t.photoReviewed : t.photoSkipped;
}

function prepareView(state, t) {
  const sample = Boolean(state.sample);
  const screening = state.draft.screening;
  const submitting = !sample && screening?.status === "submitting";
  const progress = Math.min(100, Math.max(0, Number(screening?.progress || 0)));
  const hasPhoto = Boolean(state.draft.photoBlob || state.draft.photo);
  const progressText = hasPhoto && progress < 100
    ? t.uploadProgress.replace("{percent}", progress)
    : t.analyzing;

  return layout(t, 2, `
    ${heading(sample ? t.samplePreparation : t.preparation, sample ? t.samplePrepIntro : t.prepIntro, sample ? t.sampleCase : "")}
    <ul class="status-list">
      <li><span class="tile">${icon("photo")}</span><div><strong>${t.photoUsability}</strong><p>${photoStatus(state, t)}</p></div></li>
      <li><span class="tile tile-lavender">${icon("file")}</span><div><strong>${t.summaryStatus}</strong><p>${sample ? t.prepSample : t.prepPersonal}</p></div></li>
    </ul>
    ${submitting ? `<div class="upload-progress" role="status" aria-live="polite">
      <p class="upload-progress-label">${progressText}</p>
      <progress max="100" value="${progress}" aria-label="${t.screeningSubmitting}"></progress>
    </div>` : ""}
    ${sample
      ? actions(button(t.back, "prepare-back", { symbol: "back" }), button(t.viewGuidance, "result", { tone: "primary", after: "forward" }))
      : actions(
          button(t.back, "prepare-back", { symbol: "back" }),
          submitting
            ? button(t.screeningSubmitting, "retry-screening", { tone: "primary", disabled: true })
            : screening?.status === "success" || screening?.status === "error"
              ? button(t.viewGuidance, "result", { tone: "primary", after: "forward" })
              : button(t.submitScreening, "retry-screening", { tone: "primary", after: "forward" }),
        )}
  `);
}

function normalizeBackendOutcome(result) {
  if (!result || typeof result !== "object") return "UNABLE_TO_ASSESS";
  const raw = String(result.outcome || result.triage_band || "").toUpperCase();
  if (raw === "RED" || raw === "UNABLE_TO_ASSESS" || raw === "EXPERIMENTAL_RESEARCH_ONLY" || raw === "GREEN" || raw === "YELLOW") return raw;
  return "UNABLE_TO_ASSESS";
}

function getQualityStatus(result) {
  const q = result?.quality;
  if (q && typeof q === "object") return String(q.status || "").toUpperCase();
  return String(q || result?.quality_gate?.status || "").toUpperCase();
}

function getFeedbackLists(result) {
  const problems = Array.isArray(result?.quality?.problems)
    ? result.quality.problems
    : Array.isArray(result?.problems)
      ? result.problems
      : Array.isArray(result?.quality_gate?.problems) ? result.quality_gate.problems : [];
  const instructions = Array.isArray(result?.quality?.instructions)
    ? result.quality.instructions
    : Array.isArray(result?.instructions)
      ? result.instructions
      : Array.isArray(result?.quality_gate?.instructions) ? result.quality_gate.instructions : [];
  return {
    problems: problems.filter((item) => typeof item === "string" && item.trim()),
    instructions: instructions.filter((item) => typeof item === "string" && item.trim()),
  };
}

function isResearchResult(result) {
  return Boolean(result?.disease_inference_ran || result?.research_mode_enabled) && getQualityStatus(result) === "ACCEPT";
}

function guidance(state, t, loc) {
  const sample = scenarios[state.sample];
  if (sample) {
    return {
      bandClass: `band-${state.sample}`,
      icon: sample.icon,
      bandText: loc(sample.label),
      title: loc(sample.title),
      summary: loc(sample.detail),
      nextTitle: loc(sample.nextTitle),
      nextText: loc(sample.nextText),
      tileIcon: "clinic",
      experimental: false,
      problems: [],
      instructions: [],
    };
  }

  if (state.draft.urgentBypass) {
    return {
      bandClass: "band-red",
      icon: "alert",
      bandText: t.urgentRedLabel,
      title: t.urgentBypassTitle,
      summary: t.urgentBypassSummary,
      nextTitle: t.urgentBypassNextTitle,
      nextText: t.urgentBypassNextText,
      tileIcon: "alert",
      experimental: false,
      urgentBypass: true,
      problems: [],
      instructions: [],
    };
  }

  const screening = state.draft.screening;
  if (screening?.status === "error") {
    const isOffline = screening.error?.kind === "offline" || !navigator.onLine;
    return {
      bandClass: "band-unable",
      icon: "alert",
      bandText: t.serverUnavailableBadge,
      title: t.serverUnavailableTitle,
      summary: isOffline ? t.offlineScreeningText : t.serverUnavailableText,
      nextTitle: t.unableNextTitle,
      nextText: t.unableNextText,
      tileIcon: "info",
      experimental: false,
      serverError: true,
      problems: [],
      instructions: [],
    };
  }

  if (screening?.status === "success" && screening.result) {
    const res = screening.result;
    const outcome = normalizeBackendOutcome(res);
    const research = isResearchResult(res);
    const { problems, instructions } = getFeedbackLists(res);

    const gObj = res.guidance && typeof res.guidance === "object" ? res.guidance : null;
    const gTitle = gObj?.title || res.title;
    const gSummary = gObj?.summary || res.summary || res.message;
    const gNext = gObj?.next_step || gObj?.emergency_guidance || gObj?.retake_guidance || res.next_text || (typeof res.guidance === "string" ? res.guidance : "");

    if (outcome === "RED") {
      return {
        bandClass: "band-red",
        icon: "alert",
        bandText: t.urgentRedLabel,
        title: gTitle ? escapeHtml(gTitle) : t.backendRedTitle,
        summary: gSummary ? escapeHtml(gSummary) : t.backendRedSummary,
        nextTitle: res.next_title ? escapeHtml(res.next_title) : t.backendRedNextTitle,
        nextText: gNext ? escapeHtml(gNext) : t.backendRedNextText,
        tileIcon: "alert",
        experimental: research,
        problems,
        instructions,
      };
    }

    if (research && (outcome === "EXPERIMENTAL_RESEARCH_ONLY" || outcome === "GREEN" || outcome === "YELLOW")) {
      const isGreen = outcome === "GREEN";
      return {
        bandClass: isGreen ? "band-green" : "band-yellow",
        icon: isGreen ? "check" : "clock",
        bandText: isGreen ? t.greenBandLabel : t.yellowBandLabel,
        title: gTitle ? escapeHtml(gTitle) : t.researchResultTitle,
        summary: gSummary ? escapeHtml(gSummary) : t.researchResultNote,
        nextTitle: res.next_title ? escapeHtml(res.next_title) : t.next,
        nextText: gNext ? escapeHtml(gNext) : t.personalNext,
        tileIcon: "clinic",
        experimental: true,
        problems,
        instructions,
      };
    }

    // UNABLE_TO_ASSESS or any unvalidated fallback
    return {
      bandClass: "band-unable",
      icon: "info",
      bandText: t.unableBand,
      title: gTitle ? escapeHtml(gTitle) : t.unableTitle,
      summary: gSummary ? escapeHtml(gSummary) : t.unableDefaultSummary,
      nextTitle: res.next_title ? escapeHtml(res.next_title) : t.unableNextTitle,
      nextText: gNext ? escapeHtml(gNext) : t.unableNextText,
      tileIcon: "info",
      experimental: false,
      unable: true,
      problems,
      instructions,
    };
  }

  return {
    bandClass: "band-unable",
    icon: "info",
    bandText: t.unableBand,
    title: t.unableTitle,
    summary: t.unableDefaultSummary,
    nextTitle: t.unableNextTitle,
    nextText: t.unableNextText,
    tileIcon: "info",
    experimental: false,
    unable: true,
    problems: [],
    instructions: [],
  };
}

function bandTag(state, t, loc, data = guidance(state, t, loc)) {
  return `<span class="label band-label ${data.bandClass}">${icon(data.icon)}${data.bandText}</span>`;
}

function renderFeedbackList(title, items) {
  if (!items.length) return "";
  return `<div class="feedback-block"><strong>${title}</strong><ul class="feedback-list">${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul></div>`;
}

function resultView(state, t, loc) {
  const data = guidance(state, t, loc);
  const sample = Boolean(state.sample);
  const showChemicalNote = data.urgentBypass && state.draft.answers.chemical === "yes";

  const labels = [
    bandTag(state, t, loc, data),
    sample ? sampleTag(t) : "",
    data.experimental ? `<span class="label label-experimental">${icon("info")}${t.experimentalBadge}</span>` : "",
  ].filter(Boolean).join("");

  let actionButtons;
  if (sample) {
    actionButtons = actions(button(t.back, "prepare", { symbol: "back" }), button(t.viewReport, "report", { tone: "primary", after: "forward" }));
  } else if (data.urgentBypass) {
    actionButtons = actions(button(t.editAnswers, "edit-answers", { symbol: "back" }), button(t.viewReport, "report", { tone: "primary", after: "forward" }));
  } else if (data.serverError) {
    actionButtons = actions(
      button(t.retryBtn, "retry-screening", { tone: "primary", after: "forward" }),
      button(t.retakePhotoBtn, "retake", { symbol: "camera" }),
      button(t.viewReport, "report", { tone: "quiet" }),
    );
  } else if (data.unable) {
    actionButtons = actions(
      button(t.retakePhotoBtn, "retake", { tone: "primary", symbol: "camera" }),
      button(t.retryCheckBtn, "retry-screening", { tone: "secondary" }),
      button(t.viewReport, "report", { tone: "quiet" }),
    );
  } else {
    actionButtons = actions(button(t.back, "prepare", { symbol: "back" }), button(t.viewReport, "report", { tone: "primary", after: "forward" }));
  }

  return layout(t, 2, `
    ${data.urgentBypass ? `<div class="urgent-banner" role="alert">${icon("alert")}<span>${t.urgentBypassBanner}</span></div>` : ""}
    ${heading(data.title, data.summary, sample ? t.sampleResult : t.stepTitles[2])}
    <div class="result-labels">${labels}</div>
    <div class="guidance ${data.bandClass}">
      <span class="tile">${icon(data.tileIcon)}</span><div>
        <h2>${data.nextTitle}</h2>
        <p>${data.nextText}</p>
        ${showChemicalNote ? `<p class="urgent-chemical-note"><strong>${t.urgentChemicalNote}</strong></p>` : ""}
        ${renderFeedbackList(t.unableProblemsTitle, data.problems)}
        ${renderFeedbackList(t.unableInstructionsTitle, data.instructions)}
      </div>
    </div>
    ${data.urgentBypass ? `<p class="result-reminder">${icon("shield")}${t.urgentOfflineNote}</p>` : ""}
    ${data.experimental ? `<p class="result-reminder">${icon("info")}${t.researchResultNote}</p>` : ""}
    <p class="result-reminder">${icon("info")}${t.reminder}</p>
    ${actionButtons}
  `, `<aside class="side-notes side-safety">${urgent(t)}</aside>`);
}

function reportView(state, t, loc) {
  const data = guidance(state, t, loc);
  const answers = scenarios[state.sample]?.answers ?? state.draft.answers;
  return layout(t, 2, `
    ${heading(state.sample ? t.sampleReportTitle : t.reportTitle, t.reportIntro)}
    ${state.sample ? sampleTag(t) : ""}
    ${data.experimental ? `<span class="label label-experimental">${icon("info")}${t.experimentalBadge}</span>` : ""}
    <div class="report-body"><div class="report-section"><h2>${t.reportAnswers}</h2>
      <dl class="detail-list">${questions.map((item) => {
        const selected = [].concat(answers[item.id] ?? []);
        const values = selected.map((id) => loc(item.choices[id])).join(", ");
        return `<div><dt>${loc(item.short)}</dt><dd>${values || "—"}</dd></div>`;
      }).join("")}</dl>
    </div>
    <div class="report-section"><h2>${t.reportPhoto}</h2><p>${photoStatus(state, t)}</p></div>
    <div class="report-section"><h2>${t.reportGuidance}</h2>${bandTag(state, t, loc, data)}<p>${data.nextText}</p></div>
    </div>
    <div class="report-tools">
      ${button(t.saveReport, "save-report", { symbol: "file" })}
      ${state.sample ? "" : button(t.editAnswers, "edit-answers", { tone: "quiet" })}
    </div>
    <p class="fine-print">${t.exportNote}</p>
    ${actions(button(t.backToGuidance, "result", { symbol: "back" }), button(t.referral, "referral", { tone: "primary", after: "forward" }))}
  `);
}

function referralView(state, t) {
  const isUrgent = state.sample === "red"
    || state.draft.urgentBypass
    || normalizeBackendOutcome(state.draft.screening?.result) === "RED";
  return layout(t, 2, `
    ${heading(t.referralTitle, t.referralIntro, t.preview)}
    <dl class="detail-list referral-details">
      <div><dt>${t.providerType}</dt><dd>${isUrgent ? t.urgentClinic : t.clinic}</dd></div>
      <div><dt>${t.provider}</dt><dd>${t.providerPlaceholder}</dd></div>
      <div><dt>${t.booking}</dt><dd>${t.bookingUnavailable}</dd></div>
    </dl>
    ${infoBox(t.referral, t.referralDetails, "clinic")}
    ${actions(button(t.backToReport, "report", { symbol: "back" }), button(t.homeButton, "home", { tone: "primary" }))}
  `);
}

const views = {
  home: welcome, questions: questionView, capture: captureView, review: reviewView, samples: samplesView,
  prepare: prepareView, result: resultView, report: reportView, referral: referralView,
};

export function renderScreen(state, t, loc) {
  return views[state.screen](state, t, loc);
}

export function renderDialog(key, t) {
  if (key === "clear") {
    return `<h2 id="dialog-title">${t.clearTitle}</h2><p>${t.clearDetails}</p>
      ${actions(button(t.keep, "close-dialog"), button(t.clear, "clear-check", { tone: "primary" }))}`;
  }
  const privacy = key === "privacy";
  return `<h2 id="dialog-title">${privacy ? t.privacyTitle : t.install}</h2><p>${privacy ? t.privacyDetails : t.installHelp}</p>
    ${actions(button(t.done, "close-dialog", { tone: "primary" }))}`;
}
