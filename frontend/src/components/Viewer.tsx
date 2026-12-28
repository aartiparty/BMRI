import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Niivue, NVImage } from "@niivue/niivue";
import type { LabelInfo, Seq } from "../api";
import { SEQUENCES } from "../api";

export type SliceMode = "multi" | "axial" | "coronal" | "sagittal" | "render";

export interface ViewerProps {
  images: Partial<Record<Seq, string>>;
  maskUrl: string;
  uncertaintyUrl?: string;
  background: Seq;
  labels: LabelInfo[];
  visible: Record<number, boolean>;
  maskOpacity: number;
  showUncertainty: boolean;
  uncertaintyOpacity: number;
  sliceMode: SliceMode;
  editing: boolean;
  penValue: number; // 0 = eraser
  penSize: number;
  filledPen: boolean;
  onCounts?: (counts: number[], voxelMl: number) => void;
  onEdited?: (edited: boolean) => void;
}

export interface ViewerHandle {
  undo: () => void;
  resetToAi: () => void;
  exportMask: () => Promise<Uint8Array | null>;
  isEdited: () => boolean;
}

function countLabels(bitmap: Uint8Array | null, n = 5): number[] {
  const counts = new Array(n).fill(0);
  if (!bitmap) return counts;
  for (let i = 0; i < bitmap.length; i++) {
    const v = bitmap[i];
    if (v < n) counts[v]++;
  }
  return counts;
}

function bitmapsDiffer(a: Uint8Array | null, b: Uint8Array | null): boolean {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return true;
  return false;
}

const Viewer = forwardRef<ViewerHandle, ViewerProps>(function Viewer(props, ref) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const nvRef = useRef<Niivue | null>(null);
  const rawRef = useRef<Uint8Array | null>(null); // unedited AI mask
  const loadedMaskRef = useRef<string>("");
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState("");
  const propsRef = useRef(props);
  propsRef.current = props;

  const report = () => {
    const nv = nvRef.current;
    if (!nv || !nv.volumes.length) return;
    const pd = nv.volumes[0].hdr?.pixDims ?? [1, 1, 1, 1];
    const voxelMl = (pd[1] * pd[2] * pd[3]) / 1000;
    propsRef.current.onCounts?.(countLabels(nv.drawBitmap), voxelMl);
    propsRef.current.onEdited?.(bitmapsDiffer(nv.drawBitmap, rawRef.current));
  };

  const applyLabelColors = () => {
    const nv = nvRef.current;
    if (!nv) return;
    const { labels, visible } = propsRef.current;
    const lut = new Uint8ClampedArray(256 * 4);
    for (const l of labels) {
      const o = l.value * 4;
      lut[o] = l.color[0];
      lut[o + 1] = l.color[1];
      lut[o + 2] = l.color[2];
      lut[o + 3] = visible[l.value] === false ? 0 : 255;
    }
    nv.drawLut = { lut, labels: ["", ...labels.map((l) => l.key)] };
    nv.setDrawOpacity(propsRef.current.maskOpacity);
    nv.updateGLVolume();
  };

  // NiiVue blends the outline layer with the base (first) volume, so the
  // selected sequence is moved into first place rather than just shown.
  const layersRef = useRef<{ seqs: Partial<Record<Seq, NVImage>>; unc?: NVImage }>({ seqs: {} });
  const applyLayers = () => {
    const nv = nvRef.current;
    const { seqs, unc } = layersRef.current;
    if (!nv || !seqs[propsRef.current.background]) return;
    const p = propsRef.current;
    const base = seqs[p.background]!;
    if (nv.volumes[0] !== base) nv.setVolume(base, 0);
    for (const s of SEQUENCES) {
      const i = seqs[s] ? nv.volumes.indexOf(seqs[s]!) : -1;
      if (i >= 0) nv.setOpacity(i, s === p.background ? 1 : 0);
    }
    const ui = unc ? nv.volumes.indexOf(unc) : -1;
    if (ui >= 0) nv.setOpacity(ui, p.showUncertainty ? p.uncertaintyOpacity : 0);
  };

  // create Niivue once
  useEffect(() => {
    const nv = new Niivue({
      backColor: [0.055, 0.09, 0.14, 1],
      crosshairColor: [0.98, 0.84, 0.35, 0.9],
      show3Dcrosshair: true,
      isColorbar: false,
      dragAndDropEnabled: false,
      loadingText: "Loading scan...",
    });
    nvRef.current = nv;
    if (import.meta.env.DEV) (window as unknown as { __nv: Niivue }).__nv = nv;
    nv.attachToCanvas(canvasRef.current!);
    nv.setCrosshairWidth(1);
    nv.onDrawingChanged = () => report();
    return () => {
      nvRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // (re)load the visit
  const { images, maskUrl, uncertaintyUrl } = props;
  useEffect(() => {
    const nv = nvRef.current;
    if (!nv) return;
    let cancelled = false;
    setStatus("loading");
    (async () => {
      try {
        const vols = SEQUENCES.map((s) => ({ url: images[s]!, colormap: "gray", opacity: 0 }));
        if (uncertaintyUrl) {
          vols.push({ url: uncertaintyUrl, colormap: "warm", opacity: 0, cal_min: 0.25, cal_max: 0.85 } as never);
        }
        await nv.loadVolumes(vols);
        if (cancelled) return;
        layersRef.current = {
          seqs: Object.fromEntries(SEQUENCES.map((q, i) => [q, nv.volumes[i]])),
          unc: uncertaintyUrl ? nv.volumes[SEQUENCES.length] : undefined,
        };
        const mask = propsRef.current.maskUrl;
        await nv.loadDrawingFromUrl(mask);
        loadedMaskRef.current = mask;
        rawRef.current = nv.drawBitmap ? nv.drawBitmap.slice() : null;
        nv.setDrawingEnabled(false);
        applyLayers();
        applyLabelColors();
        setStatus("ready");
        report();
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : String(e));
          setStatus("error");
        }
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [images.t1, images.t1c, images.t2, images.flair, uncertaintyUrl]);

  // swap only the outline layer (e.g. AI <-> expert reference) without reloading the scans
  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || status !== "ready" || maskUrl === loadedMaskRef.current) return;
    (async () => {
      await nv.loadDrawingFromUrl(maskUrl);
      loadedMaskRef.current = maskUrl;
      rawRef.current = nv.drawBitmap ? nv.drawBitmap.slice() : null;
      applyLabelColors();
      report();
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [maskUrl, status]);

  useEffect(applyLayers, [props.background, props.showUncertainty, props.uncertaintyOpacity, status]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(applyLabelColors, [props.visible, props.maskOpacity, props.labels, status]);

  useEffect(() => {
    const nv = nvRef.current;
    if (!nv) return;
    const map = {
      multi: nv.sliceTypeMultiplanar,
      axial: nv.sliceTypeAxial,
      coronal: nv.sliceTypeCoronal,
      sagittal: nv.sliceTypeSagittal,
      render: nv.sliceTypeRender,
    };
    nv.setSliceType(map[props.sliceMode]);
  }, [props.sliceMode, status]);

  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || status !== "ready") return;
    nv.setDrawingEnabled(props.editing);
    if (props.editing) nv.setPenValue(props.penValue, props.filledPen);
    nv.opts.penSize = props.penSize;
  }, [props.editing, props.penValue, props.filledPen, props.penSize, status]);

  useImperativeHandle(ref, () => ({
    undo() {
      nvRef.current?.drawUndo();
      report();
    },
    resetToAi() {
      const nv = nvRef.current;
      if (!nv || !rawRef.current || !nv.drawBitmap) return;
      nv.drawBitmap.set(rawRef.current);
      nv.refreshDrawing(true);
      report();
    },
    async exportMask() {
      const nv = nvRef.current;
      if (!nv) return null;
      const out = await nv.saveImage({ filename: "", isSaveDrawing: true, volumeByIndex: 0 });
      return out instanceof Uint8Array ? out : null;
    },
    isEdited() {
      return bitmapsDiffer(nvRef.current?.drawBitmap ?? null, rawRef.current);
    },
  }));

  return (
    <div className={`viewer ${props.editing ? "is-editing" : ""}`}>
      <canvas ref={canvasRef} aria-label="MRI viewer" />
      {status === "loading" && <div className="viewer-msg">Loading scan…</div>}
      {status === "error" && (
        <div className="viewer-msg viewer-err">
          The scan couldn't be loaded: {error}
        </div>
      )}
    </div>
  );
});

export default Viewer;
