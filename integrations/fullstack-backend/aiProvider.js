/**
 * Dapoer Cia AI provider untuk backend Express (repo fullstack-developer).
 *
 * Cara pasang (backend):
 *   1. Salin file ini ke backend/src/modules/pembelian/services/aiProvider.js
 *   2. Di backend/src/server.js tambahkan satu baris di bagian import:
 *        import "./modules/pembelian/services/aiProvider.js";
 *   3. Tambahkan ke backend/.env:
 *        AI_SERVICE_URL=http://localhost:8000
 *        AI_SERVICE_API_KEY=<sama dengan AI_SERVICE_API_KEY di ai-engineer/.env>
 *        AI_SERVICE_TIMEOUT_MS=30000
 *
 * Tidak butuh dependency tambahan (pakai fetch/FormData bawaan Node >= 18).
 * Jika AI_SERVICE_URL kosong, provider tidak didaftarkan dan backend tetap
 * mengembalikan 501 seperti sebelumnya.
 */
import {
  registerAiExtractionProvider,
  registerSpeechToTextProvider,
} from "./purchaseExtraction.interface.js";

const BASE_URL = (process.env.AI_SERVICE_URL || "").replace(/\/+$/, "");
const API_KEY = process.env.AI_SERVICE_API_KEY || "";
const TIMEOUT_MS = Number(process.env.AI_SERVICE_TIMEOUT_MS || 30000);

function httpError(statusCode, publicMessage, details) {
  const error = new Error(publicMessage);
  error.statusCode = statusCode;
  error.publicMessage = publicMessage;
  if (details !== undefined) error.details = details;
  return error;
}

function authHeaders() {
  return API_KEY ? { "X-API-Key": API_KEY } : {};
}

async function callAi(path, init) {
  let response;
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      ...init,
      headers: { ...authHeaders(), ...(init.headers || {}) },
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch (cause) {
    const error = httpError(503, "Layanan AI tidak dapat dihubungi. Coba lagi sebentar.");
    error.cause = cause;
    throw error;
  }

  const body = await response.json().catch(() => ({}));
  if (response.ok) return body;

  const detail = body?.detail;
  // 422 dari AI = input user tidak bisa diproses (bukan belanja / nama/jumlah kosong)
  if (response.status === 422 && detail && typeof detail === "object") {
    throw httpError(422, detail.message || "Catatan belanja tidak lengkap.", detail.items);
  }
  if (response.status === 400 || response.status === 415) {
    throw httpError(400, typeof detail === "string" ? detail : "Input audio tidak valid.");
  }
  if (response.status === 401) {
    throw httpError(502, "Backend tidak diizinkan mengakses layanan AI (cek AI_SERVICE_API_KEY).");
  }
  throw httpError(502, "Layanan AI sedang bermasalah. Coba lagi sebentar.");
}

export const aiExtractionProvider = {
  async extractPurchaseItems(text) {
    return callAi("/api/v1/backend/extract-purchase", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
  },
};

export const speechToTextProvider = {
  /**
   * referensiAudio: URL http(s) file audio (ogg/wav/mp3/m4a/oga), mis. URL file Telegram.
   */
  async transcribeAudio(referensiAudio) {
    if (!/^https?:\/\//i.test(String(referensiAudio))) {
      throw httpError(400, "referensi_audio harus berupa URL http(s) ke file audio.");
    }

    let audioRes;
    try {
      audioRes = await fetch(referensiAudio, { signal: AbortSignal.timeout(TIMEOUT_MS) });
    } catch {
      throw httpError(400, "File audio tidak dapat diunduh dari referensi_audio.");
    }
    if (!audioRes.ok) {
      throw httpError(400, "File audio tidak dapat diunduh dari referensi_audio.");
    }

    const pathname = new URL(referensiAudio).pathname;
    const filename = pathname.split("/").pop() || "audio.ogg";
    const form = new FormData();
    form.append("file", new Blob([await audioRes.arrayBuffer()]), filename);

    const result = await callAi("/api/v1/backend/transcribe", { method: "POST", body: form });
    return result.transcript;
  },
};

if (BASE_URL) {
  registerAiExtractionProvider(aiExtractionProvider);
  registerSpeechToTextProvider(speechToTextProvider);
}
