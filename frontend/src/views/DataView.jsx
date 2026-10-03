import { useEffect, useState } from "react";
import { Bar, Line } from "react-chartjs-2";
import { api } from "../api";
import "../charts";
import { C, num } from "../theme";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export default function DataView() {
  const [r, setR] = useState(null);
  const [s, setS] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    Promise.all([api.rainfall(), api.sources()]).then(([a, b]) => { setR(a); setS(b); }).catch((e) => setErr(e.message));
  }, []);
  if (err) return <div className="page"><p className="error">{err}</p></div>;
  if (!r || !s) return <div className="page"><p className="small">Loading data sources…</p></div>;

  const imd = r.imd_observed?.annual || [];
  const years = Array.from(new Set([...imd.map((d) => d.year), ...r.annual.map((d) => d.year)])).sort((a, b) => a - b);
  const byYear = (arr) => Object.fromEntries(arr.map((d) => [d.year, d.total_mm]));
  const imdY = byYear(imd), eraY = byYear(r.annual);
  const rl = r.return_levels_1day_mm;

  return (
    <div className="page">
      <h1>Data and rainfall</h1>
      <p className="lede">Everything here is built from real public data that anyone can re-download with one command. No synthetic or simulated datasets are used.</p>

      <h2>Sources</h2>
      <div className="table-scroll">
        <table className="metrics sources">
          <thead><tr><th>Dataset</th><th>Provider</th><th>Type</th><th>Used for</th></tr></thead>
          <tbody>
            {s.datasets.map((d) => (
              <tr key={d.name}>
                <th>{d.url.startsWith("http") ? <a href={d.url} target="_blank" rel="noreferrer">{d.name}</a> : d.name}</th>
                <td>{d.provider}</td>
                <td><span className="tag">{d.kind}</span></td>
                <td>{d.used_for}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Annual rainfall over Hyderabad</h2>
      <figure className="card wide">
        <Line
          data={{
            labels: years,
            datasets: [
              ...(imd.length ? [{ label: "IMD observed", data: years.map((y) => imdY[y] ?? null), borderColor: C.ink, borderWidth: 1.5, pointRadius: 0, spanGaps: false }] : []),
              { label: r.source?.startsWith("NASA") ? "NASA POWER" : "ERA5 reanalysis", data: years.map((y) => eraY[y] ?? null), borderColor: C.monsoon, borderWidth: 2, pointRadius: 0 },
            ],
          }}
          options={{ aspectRatio: 3, scales: { y: { title: { display: true, text: "mm per year" } } } }}
        />
        {r.validation_era5_vs_imd && (
          <figcaption>
            Over {r.validation_era5_vs_imd.years} overlapping years, ERA5 and IMD annual totals correlate at r = {r.validation_era5_vs_imd.pearson_r},
            mean bias {r.validation_era5_vs_imd.mean_bias_mm} mm. {r.validation_era5_vs_imd.note}
          </figcaption>
        )}
      </figure>

      <div className="grid2">
        <figure className="card">
          <figcaption>Average rain by month, {r.period[0]}–{r.period[1]}</figcaption>
          <Bar
            data={{ labels: MONTHS, datasets: [{ data: MONTHS.map((_, i) => r.monthly_climatology_mm[i + 1] ?? 0), backgroundColor: C.teal }] }}
            options={{ plugins: { legend: { display: false } }, scales: { y: { title: { display: true, text: "mm" } } } }}
          />
        </figure>
        <figure className="card">
          <figcaption>How big is a rare storm? 1-day rainfall return levels</figcaption>
          <table className="metrics narrow">
            <thead><tr><th>Return period</th><th>1-day rain</th>{r.return_levels_1hour_mm && <th>1-hour rain</th>}</tr></thead>
            <tbody>
              {Object.keys(rl).map((T) => (
                <tr key={T}><th>Once in {T} years</th><td>{num(rl[T], 0)} mm</td>{r.return_levels_1hour_mm && <td>{num(r.return_levels_1hour_mm[T], 0)} mm</td>}</tr>
              ))}
            </tbody>
          </table>
          <p className="small">Gumbel fit to annual maxima. Reanalysis smooths local cloudbursts, so station records run higher: on 13–14 October 2020 many areas recorded over 200 mm.</p>
        </figure>
      </div>

      <div className="grid2">
        <figure className="card">
          <figcaption>Wettest days in the ERA5 record</figcaption>
          <table className="metrics narrow">
            <tbody>{r.top_days.map((d) => <tr key={d.date}><th>{d.date}</th><td>{d.mm} mm</td></tr>)}</tbody>
          </table>
        </figure>
        <figure className="card">
          <figcaption>Key model parameters</figcaption>
          <table className="metrics narrow">
            <tbody>
              <tr><th>Curve number, open ground</th><td>{s.assumptions.curve_number_pervious}</td></tr>
              <tr><th>Storm-drain capacity</th><td>{s.assumptions.drain_capacity}</td></tr>
              <tr><th>Peak-hour share of daily rain</th><td>{s.assumptions.peak_hour_fraction}{r.peak_hour_fraction_heavy_days ? ` (ERA5 heavy days: ${r.peak_hour_fraction_heavy_days})` : ""}</td></tr>
              <tr><th>Musi bank exposure distance</th><td>{s.assumptions.musi_buffer_km} km</td></tr>
              <tr><th>Minimum model skill to be used in the simulator</th><td>ROC-AUC ≥ {s.assumptions.min_skill_roc_auc}</td></tr>
            </tbody>
          </table>
        </figure>
      </div>

      {r.telangana_recent && (
        <>
          <h2>Recent observed extremes (Telangana portal)</h2>
          <table className="metrics narrow">
            <thead><tr><th>Date</th><th>Location</th><th>Rain</th></tr></thead>
            <tbody>{r.telangana_recent.top_observations.map((o, i) => <tr key={i}><td>{o.date || "–"}</td><td>{o.mandal}</td><td>{o.mm} mm</td></tr>)}</tbody>
          </table>
        </>
      )}
    </div>
  );
}
