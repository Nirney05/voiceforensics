import type { components } from "./contract";

type Schemas = components["schemas"];

export type UploadResponse = Schemas["UploadResponse"];
export type JobAccepted = Schemas["JobAccepted"];
export type SessionInfo = Schemas["SessionInfo"];
export type JobSummary = Schemas["JobSummary"];
export type HistoryItem = Schemas["HistoryItem"];
export type AnalysisResult = Schemas["AnalysisResultOut"];
export type Status = JobSummary["status"];
export type Uncertainty = Schemas["Uncertainty"];
export type Assessment = Schemas["ModelAssessment"]["assessment"];
export type ModelsOut = Schemas["ModelsOut"];
export type Segments = Schemas["SegmentsOut"];
export type Region = Schemas["Region"];
export type RobustnessOut = Schemas["RobustnessOut"];
