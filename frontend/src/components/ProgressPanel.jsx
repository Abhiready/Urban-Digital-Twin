import { useEffect, useState } from "react";
import { api } from "../api";
import { MECH, num } from "../theme";

function Delta({ from, to }) {
  if (from == null || to == null) return <span className="delta-flat">–</span>;
  const d = to - from;
  const cls = Math.abs(d) < 0.01 ? "delta-flat" : d > 0 ? "delta-up" : "delta-down";
  return <span className={cls}>{d > 0 ? "+" : ""}{num(d, 2)}</span>;
}

export default function ProgressPanel() {
  const [p, setP] = useState(null);
  useEffect(() => { api.progress().then(setP).catch(() => setP(false)); }, []);
  if (!p) return null;
  const rows = Object.entries(p.models || {});
  const h0 = p.hindcast?.capstone1, h1 = p.hindcast?.now;
  return (
    <section>
      <h2>What changed since Capstone-I</h2>
      <div className="progress-grid">
        <div className="card"><strong>{p.labels.capstone1.wards} → {p.labels.now?.wards}</strong><span>wards with cited flood reports</span></div>
        <div className="card"><strong>{p.labels.capstone1.reports} → {p.labels.now?.reports}</strong><span>cited flood reports</span></div>
        <div className="card"><strong>{p.features.capstone1} → {p.features.now}</strong><span>ward features (street-level proxies added)</span></div>
        {h0 && h1 && (
          <div className="card"><strong>{num(h0.twin_roc_auc, 2)} → {num(h1.twin_roc_auc, 2)}</strong><span>October 2020 hindcast ROC-AUC (twin)</span></div>
        )}
      </div>

      {rows.length > 0 && (
        <div className="table-scroll">
          <table className="metrics">
            <thead>
              <tr>
                <th>Flood type</th><th>Capstone-I</th><th>+ new reports</th><th>+ new features</th><th>Change</th><th>Unseen zone, now</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([k, r]) => (
                <tr key={k}>
                  <th><span className="dot" style={{ background: MECH[k]?.color }} />{MECH[k]?.label || k}</th>
                  <td>{r.capstone1 ? <>{num(r.capstone1.cv_roc_auc, 2)} <small>({r.capstone1.n_positive} wards)</small></> : "–"}</td>
                  <td>{num(r.new_labels.cv_roc_auc, 2)} <small>({r.n_positive_now} wards)</small></td>
                  <td>{num(r.new_labels_and_features.cv_roc_auc, 2)}</td>
                  <td><Delta from={r.capstone1?.cv_roc_auc} to={r.new_labels_and_features.cv_roc_auc} /></td>
                  <td>{r.new_labels_and_features.spatial_roc_auc != null ? num(r.new_labels_and_features.spatial_roc_auc, 2) : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="small">
        Cross-validated ROC-AUC of the best tree model. The middle columns split the change in two: first the extra
        flood reports alone (same 14 features), then the new street-level features on top.
      </p>
      <details>
        <summary className="small">The {p.features.added.length} new street-level features</summary>
        <ul className="small">{p.features.added.map((f) => <li key={f.feature}>{f.label}</li>)}</ul>
      </details>
    </section>
  );
}