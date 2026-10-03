export const RAMP = [
  { max: 0.25, name: "Low", color: "#D6E2D0" },
  { max: 0.5, name: "Moderate", color: "#E2AE47" },
  { max: 0.75, name: "High", color: "#C0532D" },
  { max: 1.01, name: "Very high", color: "#6E1B1B" },
];

export function colorFor(v) {
  if (v == null || Number.isNaN(v)) return "#C9CFCB";
  return (RAMP.find((r) => v < r.max) || RAMP[RAMP.length - 1]).color;
}

export const BAND_COLOR = Object.fromEntries(RAMP.map((r) => [r.name, r.color]));

export const pct = (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
export const num = (v, d = 1) => (v == null ? "–" : Number(v).toFixed(d));

export const C = {
  ink: "#1E2A2F",
  paper: "#F2F4F1",
  teal: "#1D6E74",
  monsoon: "#2F5D8A",
  ochre: "#D19A2E",
  laterite: "#B23A26",
  muted: "#5E6B6F",
  rule: "#CBD3CE",
};

export const MECH = {
  river: { label: "River (Musi)", short: "River", color: "#2F5D8A" },
  waterlogging: { label: "Waterlogging & nala overflow", short: "Waterlogging", color: "#1D6E74" },
  lake_breach: { label: "Lake / tank breach", short: "Lake breach", color: "#8A5B07" },
  any: { label: "All reports pooled", short: "Pooled", color: "#5E6B6F" },
  none: { label: "No risk", short: "None", color: "#C9CFCB" },
};
