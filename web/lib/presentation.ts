import type { Status, Uncertainty } from "./types";

export const jobStatus: Record<Status, string> = {
  queued: "Queued",
  running: "Running",
  done: "Complete",
  failed: "Failed",
  cancelled: "Cancelled",
  expired: "Expired",
};

export const domainStatus: Record<Uncertainty["domain_status"], string> = {
  not_available: "Domain check unavailable",
  not_evaluated: "Input could not be checked",
  in_distribution: "Within the bundle’s reference distribution",
  out_of_distribution: "Outside the bundle’s reference distribution",
};

export const decisionReason: Record<string, string> = {
  procedural_demo: "The models were trained on procedural audio.",
  unusable_audio: "The input contains too little usable audio.",
  out_of_distribution: "The input falls outside the model bundle’s reference distribution.",
  domain_unverified: "The model bundle did not establish whether this input is in distribution.",
  model_disagreement: "Models with decisive estimates disagree.",
  abstention_band: "The primary score falls inside the validation-defined inconclusive band.",
  primary_model: "The primary score falls outside the validation-defined inconclusive band.",
};

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}
