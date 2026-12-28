import { useEffect, useState } from "react";
import {
  MODE,
  createPatient,
  fmtMl,
  listPatients,
  visitVolumes,
  type Health,
  type Patient,
} from "../api";
import { go } from "../App";
import Sparkline from "../components/Sparkline";

export default function PatientsPage({ health }: { health: Health | null }) {
  const [patients, setPatients] = useState<Patient[] | null>(null);
  const [error, setError] = useState("");
  const [label, setLabel] = useState("");
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    listPatients().then(setPatients).catch((e) => setError(String(e.message ?? e)));
  }, []);

  async function onCreate(e: React.FormEvent) {
    e.preventDefault();
    if (!label.trim()) return;
    setCreating(true);
    try {
      const p = await createPatient(label.trim(), "");
      go(`/patient/${p.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setCreating(false);
    }
  }

  return (
    <div className="page">
      <section className="intro">
        <h1>Track treated brain tumors across scans</h1>
        <p className="lede">
          BMRI measures how a treated brain tumor changes from one MRI to the next. It outlines the tumor's regions on
          each scan and highlights where the model is uncertain, while a clinician keeps the final say: outlines can be
          corrected and signed off, and only then does a scan count toward the patient's timeline.
        </p>
      </section>

      {MODE === "live" && health && !health.model_loaded && (
        <div className="notice is-warn">
          <strong>No model loaded.</strong> Put a trained model at <code>backend/models/bmri_model.pt</code> and
          restart the server. {health.model_error}
        </div>
      )}
      {error && <div className="notice is-err">{error}</div>}

      <section>
        <div className="section-head">
          <h2>Patients</h2>
          {MODE === "live" && (
            <form className="inline-form" onSubmit={onCreate}>
              <label className="sr-only" htmlFor="new-patient">
                Patient study ID
              </label>
              <input
                id="new-patient"
                placeholder="Study ID, e.g. MU-0042"
                value={label}
                onChange={(e) => setLabel(e.target.value)}
              />
              <button className="btn btn-primary" disabled={creating || !label.trim()}>
                Add patient
              </button>
            </form>
          )}
        </div>
        {MODE === "live" && (
          <p className="hint">Use study IDs only. Names, record numbers and birth dates should never be entered here.</p>
        )}

        {patients === null && !error && <p className="muted">Loading patients…</p>}
        {patients?.length === 0 && (
          <div className="empty">
            <p>There aren't any patients here yet. Add one with a study ID, then upload their first scan.</p>
          </div>
        )}
        <ul className="patient-list">
          {patients?.map((p) => {
            const visits = p.visits.filter((v) => !v.deleted && v.status === "ready");
            const series = visits.map((v) => visitVolumes(v).vols.WT ?? 0);
            const last = visits[visits.length - 1];
            const signed = visits.filter((v) => v.review).length;
            return (
              <li key={p.id}>
                <a className="patient-row" href={`#/patient/${p.id}`}>
                  <div className="pr-name">
                    <strong>{p.label}</strong>
                    <span className="muted">
                      {p.meta?.idh ? [p.meta.diagnosis, p.meta.idh].filter(Boolean).join(", ") : p.notes}
                    </span>
                  </div>
                  <div className="pr-stat">
                    <span className="num">{visits.length}</span>
                    <span className="muted">scans</span>
                  </div>
                  <div className="pr-stat">
                    <span className="num">{last ? fmtMl(visitVolumes(last).vols.WT) : "–"}</span>
                    <span className="muted">latest whole lesion</span>
                  </div>
                  <div className="pr-spark">
                    <Sparkline values={series} />
                  </div>
                  <div className="pr-status">
                    <span className={`pill ${signed === visits.length && visits.length ? "is-ok" : ""}`}>
                      {signed}/{visits.length} signed off
                    </span>
                  </div>
                </a>
              </li>
            );
          })}
        </ul>
      </section>
    </div>
  );
}
