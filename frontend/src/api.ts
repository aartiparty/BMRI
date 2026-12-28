// Data access for BMRI. Two modes:
//  - demo: static files in public/demo (works on any static host; reviews saved in this browser)
//  - live: the FastAPI backend (set VITE_API_URL, e.g. http://localhost:8000)

export type Seq = "t1" | "t1c" | "t2" | "flair";
export const SEQUENCES: Seq[] = ["t1", "t1c", "t2", "flair"];

export type RegionKey = "NETC" | "SNFH" | "ET" | "RC" | "TC" | "WT";
export type Volumes = Partial<Record<RegionKey, number>>;

export interface LabelInfo {
  value: number;
  key: RegionKey;
  name: string;
  color: [number, number, number];
}

export interface RegionRow {
  id: number;
  name: string;
  lesion_ml: number;
  pct_of_lesion: number;
  pct_of_region: number | null;
  enhancing_ml: number | null;
}

export interface AiResult {
  volumes_ml: Volumes;
  regions: RegionRow[];
  uncertainty?: {
    mean_in_lesion?: number | null;
    mean_at_boundary?: number | null;
    high_uncertainty_ml_fraction?: number | null;
  };
  voxel_spacing_mm?: number[];
  model?: { name?: string; version?: string; tta?: boolean };
  runtime_s?: number;
  device?: string;
}

export interface Review {
  decision: "approved" | "edited";
  reviewer: string;
  notes: string;
  signed_at: string;
  volumes_ml: Volumes;
  regions?: RegionRow[];
}

export interface ReferenceInfo {
  source: string;
  volumes_ml: Volumes;
  dice: Partial<Record<RegionKey, number | null>>;
}

export interface Visit {
  id: string;
  label: string;
  day: number;
  status: "processing" | "ready" | "failed";
  error?: string;
  files: Partial<Record<Seq | "mask_ai" | "mask_ref" | "uncertainty" | "mask_reviewed", string>>;
  ai: AiResult | null;
  reference?: ReferenceInfo; // expert outline, available for public test-set cases
  review: Review | null;
  review_history?: Review[];
  deleted?: { by: string; reason: string; at: string };
}

export interface PatientEvent {
  day: number;
  label: string;
}

export interface Patient {
  id: string;
  label: string;
  notes?: string;
  meta?: { diagnosis?: string; grade?: string; idh?: string };
  events: PatientEvent[];
  visits: Visit[];
}

export interface Health {
  model_loaded: boolean;
  model: { name: string; version: string; device: string } | null;
  model_error: string | null;
  atlas_loaded: boolean;
}

export const DEFAULT_LABELS: LabelInfo[] = [
  { value: 1, key: "NETC", name: "Non-enhancing tumor core", color: [255, 196, 0] },
  { value: 2, key: "SNFH", name: "Surrounding FLAIR hyperintensity", color: [0, 200, 255] },
  { value: 3, key: "ET", name: "Enhancing tissue", color: [255, 60, 90] },
  { value: 4, key: "RC", name: "Resection cavity", color: [160, 120, 255] },
];

export const COMPOSITES: Record<"TC" | "WT", number[]> = { TC: [1, 3], WT: [1, 2, 3] };

const API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "");
export const MODE: "demo" | "live" = API ? "live" : "demo";
const BASE = import.meta.env.BASE_URL;

export function fileUrl(path: string | undefined): string {
  if (!path) return "";
  if (/^https?:/.test(path)) return path;
  if (MODE === "live") return `${API}${path}`;
  return `${BASE}${path.replace(/^\//, "")}`;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? detail;
    } catch {
      /* keep status text */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json() as Promise<T>;
}

// ---------------------------------------------------------------- demo mode

interface Manifest {
  dataset: string;
  synthetic: boolean;
  labels: LabelInfo[];
  patients: Patient[];
}

let manifestCache: Promise<Manifest> | null = null;
function manifest(): Promise<Manifest> {
  manifestCache ??= fetch(`${BASE}demo/manifest.json`).then((r) => json<Manifest>(r));
  return manifestCache;
}

const reviewKey = (pid: string, vid: string) => `bmri.review.${pid}.${vid}`;

function readLocalReview(pid: string, vid: string): Review | null {
  try {
    const raw = localStorage.getItem(reviewKey(pid, vid));
    return raw ? (JSON.parse(raw) as Review) : null;
  } catch {
    return null;
  }
}

function withLocalReviews(p: Patient): Patient {
  return {
    ...p,
    visits: p.visits.map((v) => ({ ...v, review: readLocalReview(p.id, v.id) ?? v.review })),
  };
}

// ---------------------------------------------------------------- public API

export async function datasetInfo(): Promise<{ dataset: string; synthetic: boolean }> {
  if (MODE === "live") return { dataset: "Your uploads (local BMRI server)", synthetic: false };
  const m = await manifest();
  return { dataset: m.dataset, synthetic: m.synthetic };
}

export async function getLabels(): Promise<LabelInfo[]> {
  if (MODE === "live") return json<LabelInfo[]>(await fetch(`${API}/api/labels`));
  return (await manifest()).labels ?? DEFAULT_LABELS;
}

export async function getHealth(): Promise<Health | null> {
  if (MODE !== "live") return null;
  return json<Health>(await fetch(`${API}/api/health`));
}

export async function listPatients(): Promise<Patient[]> {
  if (MODE === "live") return json<Patient[]>(await fetch(`${API}/api/patients`));
  return (await manifest()).patients.map(withLocalReviews);
}

export async function getPatient(pid: string): Promise<Patient> {
  if (MODE === "live") return json<Patient>(await fetch(`${API}/api/patients/${pid}`));
  const p = (await manifest()).patients.find((x) => x.id === pid);
  if (!p) throw new Error(`No patient ${pid} in the demo data`);
  return withLocalReviews(p);
}

export async function createPatient(label: string, notes: string): Promise<Patient> {
  return json<Patient>(
    await fetch(`${API}/api/patients`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, notes }),
    }),
  );
}

export async function addEvent(pid: string, day: number, label: string): Promise<Patient> {
  return json<Patient>(
    await fetch(`${API}/api/patients/${pid}/events`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ day, label }),
    }),
  );
}

export async function uploadVisit(
  pid: string,
  day: number,
  label: string,
  files: Record<Seq, File>,
): Promise<Visit> {
  const fd = new FormData();
  fd.append("day", String(day));
  fd.append("label", label);
  for (const s of SEQUENCES) fd.append(s, files[s]);
  return json<Visit>(await fetch(`${API}/api/patients/${pid}/visits`, { method: "POST", body: fd }));
}

export interface ReviewInput {
  reviewer: string;
  notes: string;
  decision: "approved" | "edited";
  mask?: Uint8Array; // NIfTI bytes of the edited mask
  volumes_ml: Volumes; // computed in the browser (used in demo mode)
}

export async function submitReview(pid: string, vid: string, input: ReviewInput): Promise<Review> {
  if (MODE === "live") {
    const fd = new FormData();
    fd.append("reviewer", input.reviewer);
    fd.append("decision", input.decision);
    fd.append("notes", input.notes);
    if (input.decision === "edited" && input.mask) {
      fd.append("mask", new Blob([input.mask as BlobPart]), "mask_reviewed.nii");
    }
    const p = await json<Patient>(
      await fetch(`${API}/api/patients/${pid}/visits/${vid}/review`, { method: "POST", body: fd }),
    );
    return p.visits.find((v) => v.id === vid)!.review!;
  }
  const review: Review = {
    decision: input.decision,
    reviewer: input.reviewer,
    notes: input.notes,
    signed_at: new Date().toISOString(),
    volumes_ml: input.volumes_ml,
  };
  localStorage.setItem(reviewKey(pid, vid), JSON.stringify(review));
  return review;
}

export function clearDemoReview(pid: string, vid: string): void {
  localStorage.removeItem(reviewKey(pid, vid));
}

export async function deleteVisit(pid: string, vid: string, reviewer: string, reason: string) {
  const q = new URLSearchParams({ reviewer, reason });
  return json<Patient>(
    await fetch(`${API}/api/patients/${pid}/visits/${vid}?${q}`, { method: "DELETE" }),
  );
}

// ---------------------------------------------------------------- helpers

/** Volumes the timeline should use: reviewed if signed off, otherwise raw AI. */
export function visitVolumes(v: Visit): { vols: Volumes; reviewed: boolean } {
  if (v.review) return { vols: v.review.volumes_ml, reviewed: true };
  return { vols: v.ai?.volumes_ml ?? {}, reviewed: false };
}

export function fmtMl(x: number | undefined | null, digits = 1): string {
  if (x === undefined || x === null || Number.isNaN(x)) return "–";
  return `${x.toFixed(digits)} mL`;
}

export function rgb(c: [number, number, number], a = 1): string {
  return `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`;
}
