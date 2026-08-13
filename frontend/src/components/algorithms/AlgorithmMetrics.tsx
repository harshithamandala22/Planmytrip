export function AlgorithmMetrics({
  items,
}: {
  items: { label: string; value: string }[];
}) {
  if (items.length === 0) return null;
  return (
    <dl className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
      {items.map((item) => (
        <div key={item.label} className="rounded-md bg-slate-950/50 px-2 py-1.5">
          <dt className="text-slate-500">{item.label}</dt>
          <dd className="mt-0.5 font-medium text-slate-100">{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}
