export const DEFAULT_CONFIG = Object.freeze({
  apiBaseUrl: "http://127.0.0.1:8000",
  requestTimeoutMs: 15000,
  maxUploadBytes: 10_000_000,
});

function normalizeBaseUrl(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed, window.location.origin);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return parsed.href.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

export function getConfig() {
  const params = new URLSearchParams(window.location.search);
  const queryApi = normalizeBaseUrl(params.get("api"));
  const globalConfig = typeof window !== "undefined" && window.AURORA_CONFIG ? window.AURORA_CONFIG : {};
  const globalApi = normalizeBaseUrl(globalConfig.apiBaseUrl);
  const timeout = Number(globalConfig.requestTimeoutMs);
  const maxBytes = Number(globalConfig.maxUploadBytes);

  return {
    apiBaseUrl: queryApi || globalApi || DEFAULT_CONFIG.apiBaseUrl,
    requestTimeoutMs: Number.isFinite(timeout) && timeout > 0 ? timeout : DEFAULT_CONFIG.requestTimeoutMs,
    maxUploadBytes: Number.isFinite(maxBytes) && maxBytes > 0 ? maxBytes : DEFAULT_CONFIG.maxUploadBytes,
  };
}
