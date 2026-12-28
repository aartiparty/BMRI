import { useEffect, useMemo, useRef, useState } from "react";
import {
  COMPOSITES,
  MODE,
  clearDemoReview,
  fileUrl,
  fmtMl,
  getLabels,
  getPatient,
  submitReview,
  visitVolumes,
  type LabelInfo,
  type Patient,
  type RegionKey,
  type Seq,
  type Volumes,
} from "../api";
import Viewer, { type SliceMode, type ViewerHandle } from "../components/Viewer";

const SEQ_INFO: Record<Seq, { name: string; hint: string }> = {
  t1: { name: "T1", hint: "The anatomy scan, where white matter looks brighter than grey." },
  t1c: { name: "T1 + contrast", hint: "Lights up wherever the blood-brain barrier is leaking." },
  t2: { name: "T2", hint: "Fluid looks bright, so cysts, the cavity and swelling stand out." },
  flair: { name: "FLAIR", hint: "Like T2, but with free fluid darkened so that swelling and infiltration stand out." },
};

const VIEWS: { key: SliceMode; name: string }[] = [
  { key: "multi", name: "All planes" },
  { key: "axial", name: "Axial" },
  { key: "coronal", name: "Coronal" },
  { key: "sagittal", name: "Sagittal" },
  { key: "render", name: "3D" },
];

function volumesFromCounts(counts: number[], voxelMl: number): Volumes {
  const v: Volumes = { NETC: counts[1] * voxelMl, SNFH: counts[2] * voxelMl, ET: counts[3] * voxelMl, RC: counts[4] * voxelMl };
  v.TC = COMPOSITES.TC.reduce((a, l) => a + counts[l], 0) * voxelMl;
  v.WT = COMPOSITES.WT.reduce((a, l) => a + counts[l], 0) * voxelMl;
  return v;
}

const ROWS: { key: RegionKey; name: string; indent?: boolean }[] = [
  { key: "WT", name: "Whole lesion" },
  { key: "TC", name: "Tumor core", indent: true },
  { key: "ET", name: "Enhancing tissue", indent: true },
  { key: "NETC", name: "Non-enhancing core", indent: true },
  { key: "SNFH", name: "FLAIR hyperintensity", indent: true },
  { key: "RC", name: "Resection cavity" },
];

export default function VisitPage({ pid, vid }: { pid: string; vid: string }) {
  const [patient, setPatient] = useState<Patient | null>(null);
  const [labels, setLabels] = useState<LabelInfo[]>([]);
  const [error, setError] = useState("");
  const viewer = useRef<ViewerHandle>(null);

  const [bg, setBg] = useState<Seq>("flair");
  const [view, setView] = useState<SliceMode>("multi");
  const [visible, setVisible] = useState<Record<number, boolean>>({});
  const [maskOpacity, setMaskOpacity] = useState(0.55);
  const [showUnc, setShowUnc] = useState(false);
  const [uncOpacity, setUncOpacity] = useState(0.7);
  const [editing, setEditing] = useState(false);
  const [pen, setPen] = useState(3);
  const [penSize, setPenSize] = useState(2);
  const [filled, setFilled] = useState(false);
  const [live, setLive] = useState<Volumes | null>(null);
  const [edited, setEdited] = useState(false);
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("bmri.reviewer") ?? "");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [reReview, setReReview] = useState(false);
  const [source, setSource] = useState<"ai" | "ref">("ai");

  useEffect(() => {
    getPatient(pid).then(setPatient).catch((e) => setError(String(e.message ?? e)));
    getLabels().then((ls) => {
      setLabels(ls);
      setVisible(Object.fromEntries(ls.map((l) => [l.value, true])));
    });
  }, [pid]);

  const visits = useMemo(() => (patient?.visits ?? []).filter((v) => !v.deleted && v.status === "ready"), [patient]);
  const idx = visits.findIndex((v) => v.id === vid);
  const visit = visits[idx];
  const prev = idx > 0 ? visits[idx - 1] : undefined;
  const next = idx >= 0 && idx < visits.length - 1 ? visits[idx + 1] : undefined;

  const images = useMemo(() => {
    const out: Partial<Record<Seq, string>> = {};
    if (visit) (["t1", "t1c", "t2", "flair"] as Seq[]).forEach((s) => (out[s] = fileUrl(visit.files[s])));
    return out;
  }, [visit]);

  if (error) return <div className="page"><div className="notice is-err">{error}</div></div>;
  if (!patient || !labels.length) return <div className="page"><p className="muted">Loading scan…</p></div>;
  if (!visit) return <div className="page"><div className="notice is-err">This scan doesn't exist or isn't processed yet.</div></div>;

  const ai = visit.ai?.volumes_ml ?? {};
  const review = visit.review;
  const showForm = !review || reReview;
  const prevVols = prev ? visitVolumes(prev).vols : undefined;
  const refInfo = visit.reference;
  const showingRef = source === "ref" && !!visit.files.mask_ref;
  const current = showingRef ? ai : (live ?? ai);
  const maskUrl = showingRef ? fileUrl(visit.files.mask_ref) : fileUrl(
    review && review.decision === "edited" && !reReview && MODE === "live"
      ? visit.files.mask_reviewed : visit.files.mask_ai);

  async function signOff() {
    if (!reviewer.trim() || !visit) return;
    setSaving(true);
    try {
      localStorage.setItem("bmri.reviewer", reviewer.trim());
      const isEdited = viewer.current?.isEdited() ?? false;
      const mask = isEdited ? await viewer.current?.exportMask() : undefined;
      const r = await submitReview(pid, vid, {
        reviewer: reviewer.trim(),
        notes,
        decision: isEdited ? "edited" : "approved",
        mask: mask ?? undefined,
        volumes_ml: current,
      });
      setPatient({ ...patient!, visits: patient!.visits.map((v) => (v.id === vid ? { ...v, review: r } : v)) });
      setEditing(false);
      setReReview(false);
      setNotes("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }

  const unc = visit.ai?.uncertainty;
  const regions = (review?.regions && review.regions.length ? review.regions : visit.ai?.regions) ?? [];

  return (
    <div className="page page-wide">
      <p className="crumbs">
        <a href="#/">Patients</a> / <a href={`#/patient/${pid}`}>{patient.label}</a> / {visit.label}
      </p>
      <div className="visit-head">
        <div>
          <h1>{visit.label}</h1>
          <p className="muted">Day {visit.day} · scan {idx + 1} of {visits.length}</p>
        </div>
        <div className="visit-nav">
          {prev ? <a className="btn" href={`#/patient/${pid}/visit/${prev.id}`}>Previous scan</a> : <span />}
          {next ? <a className="btn" href={`#/patient/${pid}/visit/${next.id}`}>Next scan</a> : <span />}
        </div>
      </div>

      <div className="workspace">
        {/* ---------------- left: display controls */}
        <aside className="panel controls" aria-label="Display">
          <h3>Sequence</h3>
          <div className="seg-list" role="radiogroup" aria-label="MRI sequence">
            {(Object.keys(SEQ_INFO) as Seq[]).map((s) => (
              <button key={s} role="radio" aria-checked={bg === s} className={`seg-item ${bg === s ? "on" : ""}`}
                      onClick={() => setBg(s)}>
                <strong>{SEQ_INFO[s].name}</strong>
                <span>{SEQ_INFO[s].hint}</span>
              </button>
            ))}
          </div>

          <h3>View</h3>
          <div className="chips" role="radiogroup" aria-label="View">
            {VIEWS.map((v) => (
              <button key={v.key} role="radio" aria-checked={view === v.key}
                      className={`chip ${view === v.key ? "on" : ""}`} onClick={() => setView(v.key)}>{v.name}</button>
            ))}
          </div>

          <h3>Outlines</h3>
          {visit.files.mask_ref && (
            <div className="chips" role="radiogroup" aria-label="Whose outline to show">
              <button role="radio" aria-checked={!showingRef} className={`chip ${!showingRef ? "on" : ""}`}
                      onClick={() => setSource("ai")}>AI</button>
              <button role="radio" aria-checked={showingRef} className={`chip ${showingRef ? "on" : ""}`}
                      disabled={edited && !showingRef}
                      title={edited ? "Sign off or reset your edits first" : undefined}
                      onClick={() => { setEditing(false); setSource("ref"); }}>Expert reference</button>
            </div>
          )}
          {showingRef && <p className="hint">This is the outline a neuroradiologist refined for the dataset. It's here for comparison, so it can't be edited.</p>}
          <ul className="layer-list">
            {labels.map((l) => (
              <li key={l.value}>
                <label className="check">
                  <input type="checkbox" checked={visible[l.value] !== false}
                         onChange={(e) => setVisible({ ...visible, [l.value]: e.target.checked })} />
                  <span className="swatch" style={{ background: `rgb(${l.color.join(",")})` }} />
                  <span className="layer-name">{l.name}</span>
                  <span className="num muted">{fmtMl((showingRef ? refInfo?.volumes_ml : current)?.[l.key])}</span>
                </label>
              </li>
            ))}
          </ul>
          <label className="slider">
            <span>Outline opacity</span>
            <input type="range" min={0} max={1} step={0.05} value={maskOpacity}
                   onChange={(e) => setMaskOpacity(Number(e.target.value))} />
          </label>

          {visit.files.uncertainty && (
            <>
              <h3>Model uncertainty</h3>
              <label className="check">
                <input type="checkbox" checked={showUnc} onChange={(e) => setShowUnc(e.target.checked)} />
                Show where the model is unsure
              </label>
              {showUnc && (
                <>
                  <div className="unc-legend" aria-hidden="true"><span>more sure</span><i /><span>less sure</span></div>
                  <label className="slider">
                    <span>Heatmap opacity</span>
                    <input type="range" min={0.1} max={1} step={0.05} value={uncOpacity}
                           onChange={(e) => setUncOpacity(Number(e.target.value))} />
                  </label>
                </>
              )}
              <p className="hint">
                To make this map, the model reads the scan four times, flipped in different directions, and compares
                its answers. Wherever they disagree, the map glows, and those are the areas most worth a reviewer's attention.
              </p>
            </>
          )}
        </aside>

        {/* ---------------- centre: viewer */}
        <section className="viewer-wrap">
          <Viewer
            ref={viewer}
            images={images}
            maskUrl={maskUrl}
            uncertaintyUrl={visit.files.uncertainty ? fileUrl(visit.files.uncertainty) : undefined}
            background={bg}
            labels={labels}
            visible={visible}
            maskOpacity={maskOpacity}
            showUncertainty={showUnc}
            uncertaintyOpacity={uncOpacity}
            sliceMode={view}
            editing={editing}
            penValue={pen}
            penSize={penSize}
            filledPen={filled}
            onCounts={(c, ml) => setLive(volumesFromCounts(c, ml))}
            onEdited={setEdited}
          />
          {editing && (
            <div className="edit-bar" role="toolbar" aria-label="Edit outlines">
              {labels.map((l) => (
                <button key={l.value} className={`tool ${pen === l.value ? "on" : ""}`} onClick={() => setPen(l.value)}
                        title={`Draw ${l.name}`}>
                  <span className="swatch" style={{ background: `rgb(${l.color.join(",")})` }} />{l.key}
                </button>
              ))}
              <button className={`tool ${pen === 0 ? "on" : ""}`} onClick={() => setPen(0)}>Eraser</button>
              <label className="tool-check">
                <input type="checkbox" checked={filled} onChange={(e) => setFilled(e.target.checked)} /> Fill shape
              </label>
              <label className="tool-size">
                Brush
                <input type="range" min={1} max={8} value={penSize} onChange={(e) => setPenSize(Number(e.target.value))} />
              </label>
              <button className="tool" onClick={() => viewer.current?.undo()}>Undo</button>
              <button className="tool" onClick={() => viewer.current?.resetToAi()}>Reset to AI</button>
            </div>
          )}
          <p className="hint viewer-hint">
            {editing
              ? "Drag on a 2D slice to paint the selected region. With “Fill shape” on, drawing a closed outline fills it in."
              : "Click to move the crosshair, scroll to change slices, and right-drag to adjust brightness."}
          </p>
        </section>

        {/* ---------------- right: measurements and review */}
        <aside className="panel side" aria-label="Measurements and review">
          <h3>Volumes</h3>
          <table className="vol-table">
            <thead>
              <tr><th /><th className="r">AI</th>
                {edited ? <th className="r">Edited</th> : null}
                {refInfo && <th className="r">Expert</th>}
                {prevVols && <th className="r">vs previous</th>}</tr>
            </thead>
            <tbody>
              {ROWS.map((r) => {
                const a = ai[r.key], c = current[r.key], pv = prevVols?.[r.key];
                return (
                  <tr key={r.key} className={r.indent ? "indent" : ""}>
                    <th scope="row">{r.name}</th>
                    <td className="r num">{a?.toFixed(1) ?? "–"}</td>
                    {edited ? (
                      <td className={`r num ${a !== undefined && c !== undefined && Math.abs(c - a) > 0.05 ? "changed" : ""}`}>
                        {c?.toFixed(1) ?? "–"}
                      </td>
                    ) : null}
                    {refInfo && <td className="r num">{refInfo.volumes_ml[r.key]?.toFixed(1) ?? "–"}</td>}
                    {prevVols && (
                      <td className="r num">{pv !== undefined && c !== undefined ? `${c - pv >= 0 ? "+" : ""}${(c - pv).toFixed(1)}` : "–"}</td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="hint">All volumes are in mL. “vs previous” compares this scan with {prev ? prev.label : "the scan before it"}{prev?.review ? ", which has been signed off" : ""}.</p>

          {refInfo && (
            <>
              <h3>Agreement with expert outline</h3>
              <table className="vol-table">
                <thead><tr><th>Region</th><th className="r">Dice</th><th /></tr></thead>
                <tbody>
                  {(["WT", "TC", "ET", "SNFH", "NETC", "RC"] as RegionKey[]).map((k) => {
                    const d = refInfo.dice[k];
                    return (
                      <tr key={k}>
                        <th scope="row">{ROWS.find((r) => r.key === k)?.name}</th>
                        <td className="r num">{d == null ? "–" : d.toFixed(2)}</td>
                        <td className="dice-bar-cell">{d != null && <span className="dice-bar" style={{ width: `${d * 100}%` }} />}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="hint">
                Dice measures how much the two outlines overlap: 1 means a perfect match and 0 means no overlap at all.
                A dash means neither outline found that region. Very small regions are harder to score, because being off by
                only a few voxels can lower the result considerably.
              </p>
            </>
          )}

          {regions.length > 0 && (
            <>
              <h3>Brain regions involved</h3>
              <table className="vol-table regions">
                <thead><tr><th>Region</th><th className="r">mL</th><th className="r">% of lesion</th></tr></thead>
                <tbody>
                  {regions.map((r) => (
                    <tr key={r.id}>
                      <th scope="row">{r.name}</th>
                      <td className="r num">{r.lesion_ml.toFixed(1)}</td>
                      <td className="r num">{r.pct_of_lesion.toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="hint">
                How much of the lesion falls in each region of a standard brain atlas.
                {review?.decision === "edited" && MODE === "demo" ? " Calculated from the AI outlines." : ""}{" "}
                <a href="#/learn/regions">Why location matters</a>
              </p>
            </>
          )}

          <h3>Review</h3>
          {review && !reReview ? (
            <div className="signed">
              <p><strong>{review.decision === "edited" ? "Edited and signed off" : "Approved as is"}</strong></p>
              <p className="muted">by {review.reviewer}, {new Date(review.signed_at).toLocaleString()}</p>
              {review.notes && <p className="note">“{review.notes}”</p>}
              <button className="btn btn-small" onClick={() => {
                setReReview(true);
                if (MODE === "demo") clearDemoReview(pid, vid);
              }}>Review again</button>
            </div>
          ) : null}
          {showForm && (
            <div className="review-form">
              {showingRef && <p className="hint">Switch back to the AI outline when you're ready to review and sign off.</p>}
              <button className={`btn ${editing ? "btn-on" : ""}`} onClick={() => setEditing(!editing)}
                      aria-pressed={editing} disabled={showingRef}>
                {editing ? "Stop editing" : "Edit outlines"}
              </button>
              <label className="field">
                <span>Reviewer</span>
                <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Your name" />
              </label>
              <label className="field">
                <span>Notes (optional)</span>
                <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)}
                          placeholder="e.g. corrected enhancing rim on slices 80–86" />
              </label>
              <button className="btn btn-primary" disabled={!reviewer.trim() || saving || showingRef} onClick={signOff}>
                {saving ? "Signing off…" : edited ? "Sign off edited outlines" : "Approve AI outlines"}
              </button>
              {MODE === "demo" && <p className="hint">Since this is the demo, sign-offs are only saved in your own browser.</p>}
            </div>
          )}

          <h3>Model</h3>
          <dl className="meta">
            <dt>Model</dt><dd>{visit.ai?.model?.name ?? "–"} {visit.ai?.model?.version ?? ""}</dd>
            {visit.ai?.runtime_s !== undefined && (<><dt>Processing time</dt><dd>{visit.ai.runtime_s} s on {visit.ai.device}</dd></>)}
            {unc?.mean_at_boundary != null && (<><dt>Uncertainty at lesion edge</dt><dd>{(unc.mean_at_boundary * 100).toFixed(0)} / 100</dd></>)}
            {unc?.mean_in_lesion != null && (<><dt>Uncertainty inside lesion</dt><dd>{(unc.mean_in_lesion * 100).toFixed(0)} / 100</dd></>)}
          </dl>
        </aside>
      </div>
    </div>
  );
}
