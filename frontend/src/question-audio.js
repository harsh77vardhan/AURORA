// Only fixed questionnaire prompts have recordings. No answer values enter this module.
const BUNDLED_AUDIO_IDS = new Set(["eye", "symptoms", "duration", "pain", "vision", "injury"]);

export function createQuestionAudio() {
  let enabled = false;
  let current = null;
  let slower = false;

  function sync() {
    const toggle = document.querySelector('[data-action="audio-toggle"]');
    if (!toggle) return;
    const speed = document.querySelector('[data-action="audio-speed"]');
    const badge = toggle.querySelector(".voice-state");
    badge.textContent = enabled ? badge.dataset.on : badge.dataset.off;
    speed.hidden = !enabled;
    speed.setAttribute("aria-pressed", String(slower));
    toggle.setAttribute("aria-pressed", String(enabled));
    document.querySelector('[data-action="audio-replay"]').hidden = !enabled;
  }

  function stop() {
    const player = current;
    current = null;
    if (player) {
      player.pause();
      player.removeAttribute("src");
      player.load();
    }
  }

  function disable() {
    enabled = false;
    stop();
    sync();
  }

  function play(locale, id, errorMessage, missingMessage = errorMessage) {
    stop();
    sync();
    const status = document.getElementById("audio-status");
    if (!enabled || !status) return;
    status.textContent = "";
    status.classList.add("notice-error");

    if (!BUNDLED_AUDIO_IDS.has(id)) {
      status.classList.remove("notice-error");
      status.textContent = missingMessage;
      return;
    }

    const player = new Audio(new URL(`../assets/audio/${locale}/${id}.mp3`, import.meta.url));
    current = player;
    player.preservesPitch = true;
    player.playbackRate = slower ? 0.85 : 1;
    const failed = () => {
      if (current !== player) return;
      disable();
      status.classList.add("notice-error");
      status.textContent = errorMessage;
    };
    player.addEventListener("error", failed, { once: true });
    player.play().catch(failed);
  }

  function toggle(locale, id, errorMessage, missingMessage) {
    if (enabled) disable();
    else {
      enabled = true;
      play(locale, id, errorMessage, missingMessage);
    }
  }

  function changeSpeed() {
    slower = !slower;
    if (current) current.playbackRate = slower ? 0.85 : 1;
    sync();
  }

  return { disable, play, toggle, changeSpeed };
}
