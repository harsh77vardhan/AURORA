export const SAMPLE_URL = new URL("../assets/sample-eye.webp", import.meta.url).href;
const MAX_BYTES = 10_000_000;

export async function verifyImage(url, errorKey) {
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    throw new Error(errorKey);
  }
}

export async function openPhoto(file) {
  if (file.size > MAX_BYTES) throw new Error("fileSize");

  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const jpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  const png = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
    .every((byte, index) => bytes[index] === byte);
  const decoder = new TextDecoder();
  const webp = decoder.decode(bytes.slice(0, 4)) === "RIFF" &&
    decoder.decode(bytes.slice(8, 12)) === "WEBP";

  if (!jpeg && !png && !webp) throw new Error("fileType");

  const url = URL.createObjectURL(file);
  try {
    await verifyImage(url, "fileDecode");
    return url;
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

export function startCamera(facingMode) {
  return navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 960 } },
  });
}

export function stopCamera(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

export function captureFrame(video) {
  const { videoWidth, videoHeight, clientWidth, clientHeight } = video;
  if (!videoWidth || !videoHeight || !clientWidth || !clientHeight) {
    throw new Error("cameraCaptureError");
  }

  // Match the visible object-fit: cover crop so the review shows the framed area.
  const scale = Math.max(clientWidth / videoWidth, clientHeight / videoHeight);
  const width = Math.round(clientWidth / scale);
  const height = Math.round(clientHeight / scale);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("cameraCaptureError");
  context.drawImage(video, (videoWidth - width) / 2, (videoHeight - height) / 2, width, height, 0, 0, width, height);

  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("cameraCaptureError"));
    }, "image/jpeg", 0.9);
  });
}
