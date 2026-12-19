import type { Assessment, Status, Uncertainty } from "./types";

export const jobStatus: Record<Status, string> = {
  queued: "Waiting to start",
  running: "Analyzing",
  done: "Complete",
  failed: "Failed",
  cancelled: "Cancelled",
  expired: "Expired",
};

export const verdictLead: Record<Assessment, string> = {
  likely_genuine: "The main model scored this recording on the genuine side of its scale.",
  likely_synthetic: "The main model scored this recording on the synthetic side of its scale.",
  inconclusive: "The evidence is too weak or too mixed to give an answer either way.",
};

export const domainStatus: Record<Uncertainty["domain_status"], string> = {
  not_available: "These models can’t check whether your recording resembles the audio they learned from.",
  not_evaluated: "It wasn’t possible to check whether your recording resembles the audio the models learned from.",
  in_distribution: "Your recording resembles the audio the models learned from.",
  out_of_distribution: "Your recording is unlike the audio the models learned from.",
};

// Reasons that domainStatus or the demo notice already state are left out, so nothing is said twice.
export const decisionReason: Record<string, string | null> = {
  procedural_demo: null,
  out_of_distribution: null,
  domain_unverified: null,
  unusable_audio: "The recording contains too little usable audio.",
  model_disagreement: "The models gave clear answers that contradict each other.",
  abstention_band: "The main model’s score falls inside its inconclusive band.",
  primary_model: "The main model’s score falls outside its inconclusive band.",
};

const MODELS: Record<string, { label: string; about: string }> = {
  lfcc_lcnn: { label: "LFCC-LCNN", about: "Neural network that reads fine frequency detail" },
  cnn_logmel: { label: "Log-mel CNN", about: "Neural network that reads the spectrogram like a picture" },
  svm_lfcc: { label: "LFCC SVM", about: "Simpler classifier that uses summary frequency statistics" },
};

export const modelLabel = (name: string) => MODELS[name]?.label ?? name;
export const modelAbout = (name: string) => MODELS[name]?.about ?? "";

const TRANSFORMS: Record<string, string> = {
  clean: "No change", noise_white: "White noise", noise_pink: "Pink noise", mp3: "MP3 compression",
  telephone: "Phone line", reverb: "Room echo", resample_chain: "Changed sample rate",
};

export const transformLabel = (name: string) => TRANSFORMS[name] ?? name.replaceAll("_", " ");

export function paramLabel(param: string) {
  if (param === "-") return "";
  if (param === "mulaw") return "μ-law";
  if (param === "alaw") return "A-law";
  if (/^\d+(->\d+)*$/.test(param)) return `${param.split("->").map((hz) => Number(hz) / 1000).join(" → ")} kHz`;
  return param.replace("rt60=", "").replace(/^([\d.]+)(dB|kbps|s)$/, "$1 $2");
}

export const when = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}
