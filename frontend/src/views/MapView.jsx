import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import RiskMap from "../components/RiskMap.jsx";
import WardPanel from "../components/WardPanel.jsx";
import Legend from "../components/Legend.jsx";
import TargetSwitch from "../components/TargetSwitch.jsx";
import { MECH, pct, num } from "../theme";

const BLURB = {
  river: "Wards where the Musi overflows when the reservoirs release water or rain is extreme.",
  waterlogging: "Wards where streets and colonies flood because rain outpaces the drains and nalas.",
  lake_breach: "Wards below lakes and tanks that can overtop or breach in heavy rain.",
  any: "Every reported flood pooled together. Kept for comparison: mixing causes hides the signal.",
};

export default function MapView({ initialWards, targets }) {
  const [target, setTarget] = useState(targets.default === "any" ? "river" : targets.default);
  const [wards, setWards] = useState(initialWards);
  const [sel, setSel] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    if (wards?.target === target) return;
    api.wards(target).then(setWards).catch((e) => setErr(e.message));
  }, [target]);

  const info = targets.trained.find((t) => t.id === target);
  const values = useMemo(
    () => Object.fromEntries(wards.features.map((f) => [f.properties.ward_key, f.properties.susceptibility])),
    [wards]
  );
  const stats = useMemo(() => {
    const p = wards.features.map((f) => f.properties);
    const flagged = p.filter((x) => x.predicted_flood_prone).length;
    const top = [...p].sort((a, b) => b.susceptibility - a.susceptibility).slice(0, 8);
    return { n: p.length, flagged, top };
  }, [wards]);

  return (
    <div className="split">
      <section className="map-wrap">
        <header className="map-head">
          <h1>Where Hyderabad floods, and why</h1>
          <p>{BLURB[target] || MECH[target]?.label} Model trained on {info?.n_positive} wards with cited flood reports of this type.</p>
          <TargetSwitch targets={targets} value={target} onChange={setTarget} hide={["any"]} />
          {info && !info.used_in_simulator && (
            <p className="caution">
              Exploratory layer: this flood type depends on street-level drains and lake bunds, so the storm simulator
              models it with the physics-based drain and lake model.
            </p>
          )}
          {err && <p className="error">{err}</p>}
        </header>
        <RiskMap wards={wards} values={values} selected={sel} onSelect={setSel} valueLabel={`${MECH[target]?.short} susceptibility`} format={(v) => pct(v)} />
        <Legend title={`${MECH[target]?.short || ""} susceptibility`} />
      </section>
      <aside className="side">
        {sel ? (
          <WardPanel wardKey={sel} target={target} onClose={() => setSel(null)} />
        ) : (
          <div className="panel">
            <h2>Most susceptible wards</h2>
            <ol className="ranked">
              {stats.top.map((w) => (
                <li key={w.ward_key}>
                  <button onClick={() => setSel(w.ward_key)}>
                    <span>{w.ward_name}</span>
                    <strong>{pct(w.susceptibility)}</strong>
                  </button>
                </li>
              ))}
            </ol>
            <p className="small">Pick any ward to see its flood history, sources, and the factors behind its score.</p>
          </div>
        )}
      </aside>
    </div>
  );
}
