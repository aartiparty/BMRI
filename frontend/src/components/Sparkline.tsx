export default function Sparkline({ values, width = 120, height = 32 }: {
  values: number[];
  width?: number;
  height?: number;
}) {
  if (values.length < 2) return <svg width={width} height={height} aria-hidden="true" />;
  const max = Math.max(...values, 1e-6);
  const min = Math.min(...values, 0);
  const pts = values.map((v, i) => {
    const x = 3 + (i * (width - 6)) / (values.length - 1);
    const y = height - 3 - ((v - min) / (max - min || 1)) * (height - 6);
    return [x, y] as const;
  });
  const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const [lx, ly] = pts[pts.length - 1];
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label={`Whole-lesion volume over ${values.length} scans`}>
      <path d={d} fill="none" stroke="currentColor" strokeWidth="1.6" />
      <circle cx={lx} cy={ly} r="2.6" fill="currentColor" />
    </svg>
  );
}
