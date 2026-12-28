import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  MODE,
  SEQUENCES,
  addEvent,
  fmtMl,
  getPatient,
  uploadVisit,
  visitVolumes,
  type Patient,
  type RegionKey,
  type Seq,
  type Visit,
} from "../api";

const SERIES: { key: RegionKey; name: string; color: string }[] = [
  { key: "WT", name: "Whole lesion", color: "#1d2b3f" },
  { key: "TC", name: "Tumor core", color: "#c98a00" },
  { key: "ET", name: "Enhancing tissue", color: "#e0314f" },
  { key: "RC", name: "Resection cavity", color: "#7a5ce0" },
];

const SEQ_NAMES: Record<Seq, string> = { t1: "T1", t1c: "T1 + contrast", t2: "T2", flair: "FLAIR" };

function change(a?: number, b?: number): string {
  if (a === undefined || b === undefined) return "–";
  const d = b - a;
  const pct = a > 0.05 ? ` (${d >= 0 ? "+" : ""}${((d / a) * 100).toFixed(0)}%)` : "";
  return `${d >= 0 ? "+" : ""}${d.toFixed(1)} mL${pct}`;
}

function toCsv(p: Patient, visits: Visit[]): string {
  const keys: RegionKey[] = ["WT", "TC", "ET", "NETC", "SNFH", "RC"];
  const head = ["patient", "visit", "day", "source", "reviewer", "signed_at", ...keys.map((k) => `${k}_ml`)];
  const rows = visits.map((v) => {
    const { vols, reviewed } = visitVolumes(v);
    return [p.label, v.label, v.day, reviewed ? `reviewed (${v.review!.decision})` : "AI, not reviewed",
      v.review?.reviewer ?? "", v.review?.signed_at ?? "", ...keys.map((k) => vols[k] ?? "")];
  });
  return [head, ...rows].map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
}

export default function PatientPage({ pid }: { pid: string }) {
  const [p, setP] = useState<Patient | null>(null);
  const [error, setError] = useState("");
  const [shown, setShown] = useState<Record<string, boolean>>({ WT: true, TC: true, ET: true, RC: false, REF: true });

  const load = useCallback(() => {
    getPatient(pid).then(setP).catch((e) => setError(String(e.message ?? e)));
  }, [pid]);
  useEffect(load, [load]);

  // poll while any visit is still processing
  useEffect(() => {
    if (!p?.visits.some((v) => v.status === "processing")) return;
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [p, load]);

  const visits = useMemo(() => (p?.visits ?? []).filter((v) => !v.deleted), [p]);
  const ready = visits.filter((v) => v.status === "ready");
  const hasRef = ready.some((v) => v.reference);
  const data = ready.map((v) => {
    const { vols, reviewed } = visitVolumes(v);
    return { day: v.day, label: v.label, reviewed, ...vols, REF_WT: v.reference?.volumes_ml.WT };
  });

  if (error) return <div className="page"><div className="notice is-err">{error}</div></div>;
  if (!p) return <div className="page"><p className="muted">Loading patient…</p></div>;

  const csvHref = `data:text/csv;charset=utf-8,${encodeURIComponent(toCsv(p, ready))}`;

  return (
    <div className="page">
      <p className="crumbs"><a href="#/">Patients</a> / {p.label}</p>
      <div className="section-head">
        <h1>{p.label}</h1>
        <a className="btn" href={csvHref} download={`${p.label}_volumes.csv`}>Download volumes (CSV)</a>
      </div>
      {p.meta?.idh && (
        <div className="chips-row">
          {p.meta.diagnosis && <span className="pill">{p.meta.diagnosis}{p.meta.grade ? `, grade ${p.meta.grade}` : ""}</span>}
          <span className={`pill ${p.meta.idh === "IDH1-mutant" ? "is-idh" : ""}`}>{p.meta.idh}</span>
          <span className="pill">Held-out test patient</span>
        </div>
      )}
      {p.notes && !p.meta?.idh && <p className="lede">{p.notes}</p>}

      <section className="panel chart-panel">
        <div className="section-head">
          <h2>Volume over time</h2>
          <div className="series-toggles" role="group" aria-label="Regions shown on the chart">
            {hasRef && (
              <label className="check">
                <input type="checkbox" checked={!!shown.REF} onChange={(e) => setShown({ ...shown, REF: e.target.checked })} />
                <span className="swatch-line swatch-dashed" />
                Expert whole lesion
              </label>
            )}
            {SERIES.map((s) => (
              <label key={s.key} className="check">
                <input type="checkbox" checked={!!shown[s.key]}
                       onChange={(e) => setShown({ ...shown, [s.key]: e.target.checked })} />
                <span className="swatch-line" style={{ background: s.color }} />
                {s.name}
              </label>
            ))}
          </div>
        </div>
        {data.length === 0 ? (
          <div className="empty"><p>There aren't any processed scans for this patient yet.</p></div>
        ) : (
          <div className="chart">
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={data} margin={{ top: 30, right: 24, bottom: 8, left: 4 }}>
                <CartesianGrid stroke="#d5dde7" vertical={false} />
                <XAxis dataKey="day" type="number"
                       domain={[Math.min(...data.map((d) => d.day), ...p.events.map((e) => e.day)) - 15,
                                Math.max(...data.map((d) => d.day), ...p.events.map((e) => e.day)) + 15]}
                       tickFormatter={(d) => `day ${d}`} stroke="#5a6b80" fontSize={12} />
                <YAxis stroke="#5a6b80" fontSize={12} unit=" mL" width={64} />
                <Tooltip
                  formatter={(val, name) => [`${Number(val).toFixed(1)} mL`, name]}
                  labelFormatter={(d, payload) => {
                    const row = payload?.[0]?.payload as { label?: string; reviewed?: boolean } | undefined;
                    return `${row?.label ?? ""} · day ${d} · ${row?.reviewed ? "signed off" : "AI only, not reviewed"}`;
                  }}
                />
                {/* Numbered badges instead of text labels: events often fall within days of each other,
                    and full labels collide. The key under the chart spells them out. */}
                {p.events.map((e, i) => (
                  <ReferenceLine key={`${e.day}-${e.label}`} x={e.day} stroke="#8796a8" strokeDasharray="4 4"
                                 label={(props: { viewBox?: { x?: number; y?: number } }) => {
                                   const x = props.viewBox?.x ?? 0, y = (props.viewBox?.y ?? 0) - 12;
                                   return (
                                     <g>
                                       <circle cx={x} cy={y} r={9} fill="#1d2b3f" />
                                       <text x={x} y={y + 4} textAnchor="middle" fontSize={11} fontWeight={700}
                                             fill="#ffffff" fontFamily="Atkinson Hyperlegible, sans-serif">{i + 1}</text>
                                     </g>
                                   );
                                 }} />
                ))}
                {hasRef && shown.REF && (
                  <Line dataKey="REF_WT" name="Expert whole lesion" stroke="#1d2b3f" strokeWidth={1.6}
                        strokeDasharray="6 4" dot={false} isAnimationActive={false} />
                )}
                {SERIES.filter((s) => shown[s.key]).map((s) => (
                  <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2.2}
                        isAnimationActive={false}
                        dot={(props) => {
                          const { cx, cy, payload, index } = props as { cx: number; cy: number; payload: { reviewed: boolean }; index: number };
                          return (
                            <circle key={`${s.key}-${index}`} cx={cx} cy={cy} r={4.5} stroke={s.color} strokeWidth={2}
                                    fill={payload.reviewed ? s.color : "#f3f6f9"} />
                          );
                        }} />
                ))}
              </LineChart>
            </ResponsiveContainer>
            {p.events.length > 0 && (
              <ol className="event-key" aria-label="Treatment events on the chart">
                {p.events.map((e, i) => (
                  <li key={`${e.day}-${e.label}`}>
                    <span className="event-badge" aria-hidden="true">{i + 1}</span>
                    {e.label}, day {e.day}
                  </li>
                ))}
              </ol>
            )}
            <p className="hint">
              Filled points mark scans that a reviewer has checked and signed off; hollow points are model output that has not yet been reviewed.
              {hasRef && " The dashed line is the expert outline that came with the dataset, so you can see how closely the model follows it."}
              {" "}Days are counted from the date of diagnosis.
            </p>
          </div>
        )}
      </section>

      <section>
        <h2>Scans</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Scan</th><th>Day</th><th className="r">Whole lesion</th><th className="r">Change</th>
              <th className="r">Enhancing</th>
              {hasRef && <th className="r">Expert lesion</th>}
              {hasRef && <th className="r">Dice</th>}
              <th>Review</th><th />
            </tr>
          </thead>
          <tbody>
            {visits.map((v, i) => {
              const cur = visitVolumes(v).vols;
              const prevV = visits.slice(0, i).reverse().find((x) => x.status === "ready");
              const prev = prevV ? visitVolumes(prevV).vols : undefined;
              return (
                <tr key={v.id}>
                  <td><strong>{v.label}</strong></td>
                  <td>{v.day}</td>
                  {v.status === "ready" ? (
                    <>
                      <td className="r num">{fmtMl(cur.WT)}</td>
                      <td className="r num">{prev ? change(prev.WT, cur.WT) : "first scan"}</td>
                      <td className="r num">{fmtMl(cur.ET)}</td>
                      {hasRef && <td className="r num">{fmtMl(v.reference?.volumes_ml.WT)}</td>}
                      {hasRef && <td className="r num">{v.reference?.dice.WT?.toFixed(2) ?? "–"}</td>}
                      <td>
                        {v.review
                          ? <span className="pill is-ok">Signed off by {v.review.reviewer}</span>
                          : <span className="pill">Needs review</span>}
                      </td>
                      <td className="r"><a className="btn btn-small" href={`#/patient/${p.id}/visit/${v.id}`}>Open</a></td>
                    </>
                  ) : v.status === "processing" ? (
                    <td colSpan={hasRef ? 7 : 5}><span className="pill is-busy">Segmenting… this can take a few minutes</span></td>
                  ) : (
                    <td colSpan={hasRef ? 7 : 5}><span className="pill is-err">Failed: {v.error}</span></td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      {MODE === "live" && <AddVisit patient={p} onDone={load} />}
      {MODE === "live" && <AddEvent patient={p} onDone={setP} />}
    </div>
  );
}

function AddVisit({ patient, onDone }: { patient: Patient; onDone: () => void }) {
  const [files, setFiles] = useState<Partial<Record<Seq, File>>>({});
  const [day, setDay] = useState("");
  const [label, setLabel] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const complete = SEQUENCES.every((s) => files[s]) && day !== "";

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      await uploadVisit(patient.id, Number(day), label, files as Record<Seq, File>);
      setFiles({});
      setDay("");
      setLabel("");
      onDone();
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h2>Upload a scan</h2>
      <p className="hint">
        Add the four sequences from one visit as NIfTI files (.nii or .nii.gz). They need to be skull-stripped and
        aligned to each other already. Please use days since a reference date rather than real dates.
      </p>
      <form className="upload-grid" onSubmit={submit}>
        {SEQUENCES.map((s) => (
          <label key={s} className={`file-drop ${files[s] ? "has-file" : ""}`}>
            <span className="fd-title">{SEQ_NAMES[s]}</span>
            <span className="fd-name">{files[s]?.name ?? "Choose file"}</span>
            <input type="file" accept=".nii,.gz"
                   onChange={(e) => setFiles({ ...files, [s]: e.target.files?.[0] })} />
          </label>
        ))}
        <label className="field">
          <span>Day</span>
          <input type="number" value={day} onChange={(e) => setDay(e.target.value)} placeholder="e.g. 120" />
        </label>
        <label className="field">
          <span>Name (optional)</span>
          <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="e.g. 3-month follow-up" />
        </label>
        <button className="btn btn-primary" disabled={!complete || busy}>
          {busy ? "Uploading…" : "Upload and segment"}
        </button>
      </form>
      {err && <div className="notice is-err">{err}</div>}
    </section>
  );
}

function AddEvent({ patient, onDone }: { patient: Patient; onDone: (p: Patient) => void }) {
  const [day, setDay] = useState("");
  const [label, setLabel] = useState("");
  return (
    <section className="panel">
      <h2>Add a treatment event</h2>
      <p className="hint">Events show up as markers on the timeline, which makes it much easier to read a change in volume against what was happening in treatment.</p>
      <form className="inline-form" onSubmit={async (e) => {
        e.preventDefault();
        onDone(await addEvent(patient.id, Number(day), label));
        setDay("");
        setLabel("");
      }}>
        <input type="number" placeholder="Day" value={day} onChange={(e) => setDay(e.target.value)} aria-label="Day" />
        <input placeholder="e.g. Radiotherapy ends" value={label} onChange={(e) => setLabel(e.target.value)} aria-label="Event" />
        <button className="btn" disabled={!day || !label}>Add event</button>
      </form>
    </section>
  );
}
