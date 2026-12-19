import { useEffect, useState } from "react";
import { Bar, Line } from "react-chartjs-2";
import { api } from "../api";
import "../charts";
import TargetSwitch from "../components/TargetSwitch.jsx";
import RiskMap from "../components/RiskMap.jsx";
import Legend from "../components/Legend.jsx";
import ProgressPanel from "../components/ProgressPanel.jsx";
import { C, MECH, num, pct } from "../theme";

const LINE_COLORS = [C.muted, C.teal, C.laterite, C.ochre];
const HEADLINE_HINDCAST = ["Digital twin (station rain + gated ML + physics)", "Physics only (station rain, no ML)"];

export default function ModelView({ targets, wards }) {
  const [m, setM] = useState(null);
  const [hc, setHc] = useState(null);
  const [err, setErr] = useState(null);
  const [target, setTarget] = useState(targets.default);
  useEffect(() => {
    api.model().then(setM).catch((e) => setErr(e.message));
    api.hindcast().then(setHc).catch(() => setHc(false));
  }, []);
  if (err) return <div className="page"><p className="error">{err}</p></div>;
  if (!m) return <div className="page"><p className="small">Loading model report…</p></div>;

  const T = m.targets[target];
  const cvKey = T.cv_key;
  const names = Object.keys(T.models);
  const dep = T.models[T.deployed_model];
  const [[tn, fp], [fn, tp]] = dep.confusion_matrix_oof;
  const labels = m.feature_labels;
  const shapSorted = Object.entries(T.shap_mean_abs).sort((a, b) => b[1] - a[1]);
  const permSorted = Object.entries(T.permutation_importance).sort((a, b) => b[1].mean - a[1].mean);
  const simUse = (k, t) =>
    k === "any" ? "Comparison only" : t.deployed_cv_roc_auc.mean >= targets.min_skill_roc_auc ? "ML model" : "Physics model";

  return (
    <div className="page">
      <h1>How well the models hold up</h1>
      <p className="lede">
        Floods in Hyderabad have different causes, so each cause gets its own model. Every score below is measured on wards
        the model did not train on, including a test where a whole zone of the city is held out.
      </p>

      <h2>Results by flood type</h2>
      <div className="table-scroll">
        <table className="metrics">
          <thead><tr><th>Flood type</th><th>Labelled wards</th><th>ROC-AUC</th><th>ROC-AUC, unseen zone</th><th>Simulator uses</th></tr></thead>
          <tbody>
            {Object.entries(m.targets).map(([k, t]) => {
              const d = t.models[t.deployed_model];
              return (
                <tr key={k} className={k === target ? "deployed" : ""}>
                  <th><span className="dot" style={{ background: MECH[k]?.color }} />{t.label}</th>
                  <td>{t.n_positive}</td>
                  <td>{num(t.deployed_cv_roc_auc.mean, 2)} <small>± {num(t.deployed_cv_roc_auc.std, 2)}</small></td>
                  <td>{d.spatial_cv_leave_one_zone_out ? num(d.spatial_cv_leave_one_zone_out.roc_auc, 2) : "–"}</td>
                  <td>{simUse(k, t)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="small">
        ROC-AUC: 0.5 is a coin flip, 1.0 is perfect. The simulator uses an ML model where its ROC-AUC reaches {targets.min_skill_roc_auc};
        drain- and lake-driven flooding is modelled with the physics-based hazard model.
      </p>

      <ProgressPanel />

      <h2>Inside one model</h2>
      <TargetSwitch targets={targets} value={target} onChange={setTarget} />
      <div className="grid2">
        <figure className="card">
          <figcaption>What drives the {MECH[target]?.short.toLowerCase()} score (mean |SHAP|)</figcaption>
          <Bar
            data={{ labels: shapSorted.map(([f]) => labels[f] || f),
                    datasets: [{ data: shapSorted.map(([, v]) => v), backgroundColor: MECH[target]?.color || C.teal }] }}
            options={{ indexAxis: "y", plugins: { legend: { display: false } }, aspectRatio: 1.1 }}
          />
        </figure>
        <figure className="card">
          <figcaption>ROC curves (wards not seen in training)</figcaption>
          <Line
            data={{
              datasets: [
                ...names.map((n, i) => ({
                  label: n, data: T.models[n].roc_curve_oof.map((p) => ({ x: p.fpr, y: p.tpr })),
                  borderColor: LINE_COLORS[i % 4], borderWidth: n === T.deployed_model ? 3 : 1.5, pointRadius: 0, stepped: true,
                })),
                { label: "Chance", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: C.rule, borderDash: [4, 4], pointRadius: 0 },
              ],
            }}
            options={{
              parsing: false, aspectRatio: 1.1,
              scales: { x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False positive rate" } },
                        y: { min: 0, max: 1, title: { display: true, text: "True positive rate" } } },
            }}
          />
        </figure>
      </div>

      <details className="more">
        <summary>Model comparison and all metrics</summary>
        <div className="table-scroll">
          <table className="metrics">
            <thead>
              <tr><th>Model</th><th>ROC-AUC (CV)</th><th>PR-AUC</th><th>F1</th><th>Precision</th><th>Recall</th><th>Brier</th><th>ROC-AUC, unseen zone</th></tr>
            </thead>
            <tbody>
              {names.map((n) => {
                const r = T.models[n];
                const cv = r[cvKey];
                return (
                  <tr key={n} className={n === T.deployed_model ? "deployed" : ""}>
                    <th>{n}{n === T.deployed_model && <span className="tag">in use</span>}</th>
                    <td>{num(cv.roc_auc.mean, 3)} <small>± {num(cv.roc_auc.std, 3)}</small></td>
                    <td>{num(r.oof.pr_auc, 3)}</td>
                    <td>{num(r.oof.f1, 3)}</td>
                    <td>{num(r.oof.precision, 3)}</td>
                    <td>{num(r.oof.recall, 3)}</td>
                    <td>{num(r.oof.brier, 3)}</td>
                    <td>{r.spatial_cv_leave_one_zone_out ? num(r.spatial_cv_leave_one_zone_out.roc_auc, 3) : "–"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small">10× repeated stratified cross-validation; F1, precision and recall at each model's F1-optimal threshold.
          A random guess scores PR-AUC {num(T.n_positive / m.n_wards, 2)} here.</p>
        <div className="grid2">
          <figure className="card">
            <figcaption>{T.deployed_model}: confusion matrix</figcaption>
            <table className="cm">
              <thead><tr><th /><th>Predicted not prone</th><th>Predicted prone</th></tr></thead>
              <tbody>
                <tr><th>No report</th><td className="ok">{tn}</td><td className="bad">{fp}</td></tr>
                <tr><th>Reported</th><td className="bad">{fn}</td><td className="ok">{tp}</td></tr>
              </tbody>
            </table>
            <p className="small">Some "false positives" may be real but unreported flooding.</p>
          </figure>
          <figure className="card">
            <figcaption>Permutation importance (drop in ROC-AUC)</figcaption>
            <Bar
              data={{ labels: permSorted.map(([f]) => labels[f] || f),
                      datasets: [{ data: permSorted.map(([, v]) => v.mean), backgroundColor: C.monsoon }] }}
              options={{ indexAxis: "y", plugins: { legend: { display: false } }, aspectRatio: 1.1 }}
            />
          </figure>
        </div>
      </details>

      <h2>Validation against a real event: October 2020</h2>
      {hc === null && <p className="small">Loading…</p>}
      {hc === false && <p className="small">The October 2020 validation has not been run yet.</p>}
      {hc && (
        <>
          <p className="lede">
            The simulator was run with the rain each ward actually received on 13 October 2020 ({hc.rainfall.stations_used.length} weather
            stations, {num(hc.rainfall.ward_min_mm, 0)}–{num(hc.rainfall.ward_max_mm, 0)} mm), lakes full and the Himayat Sagar gates open,
            and compared with the {hc.truth.n_flooded} wards named in October 2020 flood reports.
          </p>
          <div className="table-scroll">
            <table className="metrics">
              <thead><tr><th>Ranking</th><th>ROC-AUC</th><th>Reported wards in its top {hc.truth.n_flooded}</th></tr></thead>
              <tbody>
                {hc.results.filter((r) => HEADLINE_HINDCAST.includes(r.method)).map((r) => (
                  <tr key={r.method}><th>{r.method}</th><td>{num(r.roc_auc, 2)}</td><td>{r.hits_in_top_k}</td></tr>
                ))}
                <tr><th>Random ranking</th><td>0.50</td><td>about {hc.truth.random_expected_hits_in_top_k}</td></tr>
              </tbody>
            </table>
          </div>
          <p className="small">
            Finding: in an extreme storm, which colony floods is decided by local structures such as tank bunds and nalas
            more than by ward-level terrain or rainfall totals. Street-level drain and lake-bund data is the next step.
          </p>
          <details className="more">
            <summary>Hindcast map, all rankings and caveats</summary>
            <div className="grid2">
              <figure className="card">
                <figcaption>Hindcast risk, 13–14 Oct 2020</figcaption>
                <div style={{ height: 360, position: "relative", display: "flex", flexDirection: "column" }}>
                  <RiskMap wards={wards} values={Object.fromEntries(hc.wards.map((w) => [w.ward_key, w.risk]))}
                    valueLabel="Hindcast risk" format={(v) => pct(v)} />
                  <Legend title="Hindcast risk" />
                </div>
              </figure>
              <figure className="card">
                <figcaption>All rankings compared</figcaption>
                <table className="metrics narrow">
                  <thead><tr><th>Ranking</th><th>ROC-AUC</th><th>Hits</th></tr></thead>
                  <tbody>
                    {hc.results.map((r) => (
                      <tr key={r.method} title={r.note}><th>{r.method}</th><td>{num(r.roc_auc, 2)}</td><td>{r.hits_in_top_k}</td></tr>
                    ))}
                  </tbody>
                </table>
                <p className="small">Rainfall interpolation check (leave one station out): typical error {hc.rainfall.leave_one_station_out.mae_mm} mm.</p>
              </figure>
            </div>
            <ul className="notes small">{hc.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
          </details>
        </>
      )}

      <h2>Limitations</h2>
      <ul className="notes">
        <li>Flood labels come from official and news reports, so some flooded wards are missing from them.</li>
        <li>Ward-level public data cannot see drain condition or lake bund strength, which drive waterlogging and tank breaches.</li>
      </ul>
    </div>
  );
}