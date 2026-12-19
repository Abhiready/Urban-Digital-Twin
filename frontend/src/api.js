async function req(path, opts = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

export const api = {
  health: () => req("/health"),
  targets: () => req("/targets"),
  wards: (target) => req(`/wards${target ? `?target=${target}` : ""}`),
  ward: (key, target) => req(`/wards/${key}${target ? `?target=${target}` : ""}`),
  explain: (key, target, urbanization_pct = 0) =>
    req(`/explain/${key}?urbanization_pct=${urbanization_pct}${target ? `&target=${target}` : ""}`),
  model: () => req("/model"),
  rainfall: () => req("/rainfall"),
  hindcast: () => req("/hindcast"),
  progress: () => req("/progress"),
  sources: () => req("/sources"),
  presets: () => req("/scenarios/presets"),
  simulate: (params) => req("/simulate", { method: "POST", body: JSON.stringify(params) }),
  scenarios: () => req("/scenarios"),
  saveScenario: (name, params) => req("/scenarios", { method: "POST", body: JSON.stringify({ name, params }) }),
  deleteScenario: (id) => req(`/scenarios/${id}`, { method: "DELETE" }),
};