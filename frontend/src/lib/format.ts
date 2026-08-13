export function clockFromIso(iso: string | null | undefined): string {
  if (!iso) return "—";
  const timePart = iso.includes("T") ? iso.split("T")[1] : iso;
  return timePart.slice(0, 5);
}

export function formatMinutes(minutes: number | null | undefined): string {
  if (minutes == null || Number.isNaN(minutes)) return "—";
  const total = Math.round(minutes);
  if (total < 60) return `${total} min`;
  const h = Math.floor(total / 60);
  const m = total % 60;
  return m ? `${h}h ${m}m` : `${h}h`;
}

export function formatDistanceKm(km: number | null | undefined): string {
  if (km == null || Number.isNaN(km)) return "—";
  return km < 10 ? `${km.toFixed(1)} km` : `${Math.round(km)} km`;
}

export function formatCostInr(amount: number | null | undefined): string {
  if (amount == null || Number.isNaN(amount)) return "—";
  return `₹${Math.round(amount).toLocaleString("en-IN")}`;
}

export function travelModeLabel(mode: string | null | undefined): string {
  switch ((mode ?? "").toUpperCase()) {
    case "DRIVING":
    case "CAR":
      return "Car";
    case "WALKING":
      return "Walking";
    case "TRANSIT":
      return "Transit";
    case "BICYCLING":
    case "BICYCLE":
    case "CYCLING":
      return "Bicycle";
    default:
      return mode ? mode.replace(/_/g, " ").toLowerCase() : "Travel";
  }
}

export function suitabilityLabel(raw: string | null | undefined): string {
  if (!raw) return "Unavailable";
  return raw.replace(/_/g, " ");
}

export function circledSequence(n: number): string {
  if (n >= 1 && n <= 20) {
    return String.fromCharCode(0x2460 + n - 1);
  }
  return String(n);
}
