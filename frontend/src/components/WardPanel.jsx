import { useEffect, useState } from "react";
import { api } from "../api";
import { pct, num, colorFor, MECH } from "../theme";
import ShapBars from "./ShapBars.jsx";

const SHOW = [
  ["rel_elev_m", (v) => `${v > 0 ? "+" : ""}${num(v, 0)} m`],
  ["upstream_lake_ha_3km", (v) => `${num(v, 0)} ha`],
  ["low_lying_frac", (v) => pct(v)],
  ["dist_musi_km", (v) => `${num(v, 1)} km`],
  ["dist_waterbody_km", (v) => `${num(v, 2)} km`],
  ["imperviousness", (v) => pct(v)],
  ["green_frac", (v) => pct(v)],
];

export default function WardPanel({ wardKey, target, scenarioRow, onClose }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    if (!wardKey) return;
    setD(null);
    setErr(null);
    api.ward(wardKey, target).then(setD).catch((e) => setErr(e.message));
  }, [wardKey, target]);

  if (!wardKey) {
    return (
      <div className="panel empty">
        <p>Select a ward on the map to see its flood history and what drives its score.</p>
      </div>
    );
  }
  if (err) return <div className="panel"><p className="error">{err}</p></div>;
  if (!d) return <div className="panel"><p className="small">Loading ward…</p></div>;
  const w = d.ward;
  return (
    <div className="panel">
      <button className="close" onClick={onClose} aria-label="Close ward details">×</button>
      <p className="zone">Ward {w.ward_no}, {w.zone}</p>
      <h2>{w.ward_name}</h2>
      <div className="score">
        <span className="swatch" style={{ background: colorFor(w.susceptibility) }} />
        <div>
          <strong>{pct(w.susceptibility)}</strong>
          <span>{d.explanation.target_label.toLowerCase()} susceptibility</span>
        </div>
      </div>
      <div className="by-type">
        {Object.entries(d.susceptibility_by_target).map(([k, v]) => (
          k === "any" ? null : <span key={k} className={k === d.explanation.target ? "on" : ""}>{MECH[k]?.short}: <b>{pct(v)}</b></span>
        ))}
      </div>
      {scenarioRow && (
        <div className="scenario-box">
          <div><strong>{pct(scenarioRow.risk)}</strong><span>risk in this storm ({scenarioRow.band}){scenarioRow.dominant !== "none" ? `, driven by ${MECH[scenarioRow.dominant]?.short.toLowerCase()}` : ""}</span></div>
          <dl>
            <dt>Waterlogging risk</dt><dd>{pct(scenarioRow.risk_waterlogging)}</dd>
            <dt>River risk</dt><dd>{pct(scenarioRow.risk_river)}</dd>
            <dt>Lake-breach risk</dt><dd>{pct(scenarioRow.risk_lake_breach)}</dd>
            <dt>Runoff</dt><dd>{num(scenarioRow.runoff_mm, 0)} mm ({pct(scenarioRow.runoff_coeff)} of rain)</dd>
            <dt>Peak runoff vs drains</dt><dd>{num(scenarioRow.peak_runoff_mm_hr)} / {num(scenarioRow.effective_drain_capacity_mm_hr)} mm/hr</dd>
            <dt>Musi release exposure</dt><dd>{scenarioRow.musi_exposed ? "Yes" : "No"}</dd>
          </dl>
        </div>
      )}

      <h3>Reported floods</h3>
      {d.reports.length === 0 ? (
        <p className="small">No flood reports found for this ward in the sources used.</p>
      ) : (
        <ul className="reports">
          {d.reports.map((r, i) => (
            <li key={i}>
              <strong>{r.event}</strong> — {r.locality_reported}
              <span className="mech" style={{ borderColor: MECH[r.mechanism]?.color, color: MECH[r.mechanism]?.color }}>
                {MECH[r.mechanism]?.short}
              </span>
              <a href={r.source_url} target="_blank" rel="noreferrer">{r.source_name}</a>
            </li>
          ))}
        </ul>
      )}

      <h3>Why the model rates it this way</h3>
      <ShapBars explanation={d.explanation} />

      <h3>Ward vs city median</h3>
      <table className="compare">
        <tbody>
          {SHOW.map(([k, f]) => (
            <tr key={k}>
              <th>{d.feature_labels[k]}</th>
              <td>{f(w[k])}</td>
              <td className="muted">{f(d.city_median[k])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
