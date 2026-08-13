import L from "leaflet";

import { circledSequence } from "@/lib/format";

const PRIORITY_RING: Record<string, string> = {
  MUST_VISIT: "#f43f5e",
  NICE_TO_HAVE: "#fbbf24",
  DISCOVERED: "#38bdf8",
};

export function createSequenceIcon(
  sequence: number,
  priority: string,
  selected: boolean,
): L.DivIcon {
  const ring = PRIORITY_RING[priority] ?? "#94a3b8";
  const star = priority === "MUST_VISIT" ? "★" : "";
  const scale = selected ? 1.12 : 1;
  const html = `
    <div style="
      transform: scale(${scale});
      width: 28px; height: 28px;
      border-radius: 9999px;
      background: #0f172a;
      border: 2px solid ${ring};
      color: #f8fafc;
      font: 600 12px/28px ui-sans-serif, system-ui, sans-serif;
      text-align: center;
      box-shadow: 0 2px 8px rgba(0,0,0,0.45);
      position: relative;
    ">
      ${circledSequence(sequence)}
      ${
        star
          ? `<span style="position:absolute;top:-6px;right:-4px;font-size:10px;color:${ring};">${star}</span>`
          : ""
      }
    </div>`;
  return L.divIcon({
    className: "pmt-seq-marker",
    html,
    iconSize: [28, 28],
    iconAnchor: [14, 14],
    popupAnchor: [0, -14],
  });
}
