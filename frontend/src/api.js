export class ApiError extends Error {
  constructor(kind, message, status = 0, payload = null) {
    super(message);
    this.name = "ApiError";
    this.kind = kind; // "network" | "timeout" | "http" | "aborted" | "invalid"
    this.status = status;
    this.payload = payload;
  }
}

function parseJsonSafe(text) {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function extensionForMime(mime) {
  if (mime === "image/png") return "png";
  if (mime === "image/webp") return "webp";
  return "jpg";
}

export async function checkCapabilities(config) {
  const controller = new AbortController();
  const timeoutMs = config?.requestTimeoutMs ?? 15000;
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const baseUrl = (config?.apiBaseUrl || "http://127.0.0.1:8000").replace(/\/+$/, "");

  try {
    const response = await fetch(`${baseUrl}/api/v1/capabilities`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    const text = await response.text();
    const payload = parseJsonSafe(text);
    if (!response.ok) {
      throw new ApiError("http", payload?.detail || payload?.message || `HTTP ${response.status}`, response.status, payload);
    }
    if (!payload || typeof payload !== "object") {
      throw new ApiError("invalid", "Invalid capabilities response", response.status, text);
    }
    return payload;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error?.name === "AbortError") throw new ApiError("timeout", "Capabilities request timed out", 0);
    throw new ApiError("network", error?.message || "Network error", 0);
  } finally {
    window.clearTimeout(timer);
  }
}

export function submitScreening({ baseUrl, timeoutMs = 15000, locale = "en", symptoms = {}, photoBlob = null, onProgress } = {}) {
  const normalizedBase = (baseUrl || "http://127.0.0.1:8000").replace(/\/+$/, "");
  const normalizedSymptoms = { ...(symptoms || {}) };
  if ("chemical" in normalizedSymptoms && !("chemical_exposure" in normalizedSymptoms)) {
    normalizedSymptoms.chemical_exposure = normalizedSymptoms.chemical;
  }

  const formData = new FormData();
  formData.append("language", locale);
  formData.append("symptoms_json", JSON.stringify(normalizedSymptoms));

  if (photoBlob) {
    const filename = photoBlob instanceof File && photoBlob.name
      ? photoBlob.name
      : `eye-photo.${extensionForMime(photoBlob.type)}`;
    formData.append("image", photoBlob, filename);
  }

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${normalizedBase}/api/v1/screening`, true);
    xhr.timeout = timeoutMs;
    xhr.setRequestHeader("Accept", "application/json");

    xhr.upload.addEventListener("progress", (event) => {
      if (typeof onProgress !== "function") return;
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(100, Math.max(0, Math.round((event.loaded / event.total) * 100))));
      }
    });

    xhr.ontimeout = () => {
      reject(new ApiError("timeout", "Screening request timed out", 0));
    };

    xhr.onerror = () => {
      reject(new ApiError("network", "Could not reach screening server", 0));
    };

    xhr.onabort = () => {
      reject(new ApiError("aborted", "Screening request aborted", 0));
    };

    xhr.onload = () => {
      const payload = parseJsonSafe(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) {
        if (typeof onProgress === "function") onProgress(100);
        if (!payload || typeof payload !== "object") {
          reject(new ApiError("invalid", "Invalid JSON response from server", xhr.status, xhr.responseText));
          return;
        }
        resolve(payload);
        return;
      }

      const detail = payload?.detail || payload?.message || `HTTP ${xhr.status}`;
      reject(new ApiError("http", detail, xhr.status, payload));
    };

    xhr.send(formData);
  });
}
