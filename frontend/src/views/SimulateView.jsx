import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import RiskMap from "../components/RiskMap.jsx";
import RainGauge from "../components/RainGauge.jsx";
import WardPanel from "../components/WardPanel.jsx";
import Legend from "../components/Legend.jsx";
import { BAND_COLOR, MECH, pct, num } from "../theme";

const DEFAULTS = {
  rain_24h_mm: 100, peak_intensity_mm_hr: null, urbanization_pct: 0,
  drain_blockage_pct: 0, wet_antecedent: false, reservoir_release: false,
};

export default function SimulateView({ wards }) {
  const [params, setParams] = useState(DEFAULTS);
  const [presets, setPresets] = useState([]);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [sel, setSel] = useState(null);
  const [saved, setSaved] = useState([]);
  const [name, setName] = useState("");
  const timer = useRef();

  useEffect(() => {
    api.presets().then(setPresets).catch(() => {});
    api.scenarios().then(setSaved).catch(() => {});
  }, []);

  useEffect(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      setBusy(true);
      try {
        setRes(await api.simulate(params));
        setErr(null);
      } catch (e) {
        setErr(e.message);
      } finally {
        setBusy(false);
      }
    }, 250);
    return () => clearTimeout(timer.current);
  }, [params]);

  const set = (k) => (v) => setParams((p) => ({ ...p, [k]: v }));
  const values = useMemo(() => Object.fromEntries((res?.wards || []).map((w) => [w.ward_key, w.risk])), [res]);
  const rowFor = (k) => res?.wards.find((w) => w.ward_key === k);

  const applyPreset = (p) =>
    setParams({
      ...DEFAULTS,
      rain_24h_mm: p.rain_24h_mm,
      peak_intensity_mm_hr: p.peak_intensity_mm_hr,
      wet_antecedent: !!p.wet_antecedent,
      reservoir_release: !!p.reservoir_release,
    });

  const save = async () => {
    if (!name.trim()) return;
    await api.saveScenario(name.trim(), params);
    setName("");
    setSaved(await api.scenarios());
  };
  const remove = async (id) => {
    await api.deleteScenario(id);
    setSaved(await api.scenarios());
  };

  const s = res?.summary;
  const total = s ? Object.values(s.band_counts).reduce((a, b) => a + b, 0) : 0;

  return (
    <div className="sim">
      <section className="controls">
        <h1>Simulate a storm</h1>
        <div className="presets">
          {presets.map((p) => (
            <button key={p.id} className="chip" onClick={() => applyPreset(p)} title={p.note}>
              {p.label}<span>{p.rain_24h_mm} mm</span>
            </button>
          ))}
        </div>
        <RainGauge
          value={params.rain_24h_mm}
          onChange={(v) => setParams((p) => ({ ...p, rain_24h_mm: v, peak_intensity_mm_hr: null }))}
          marks={presets.map((p) => ({ label: p.label, mm: p.rain_24h_mm }))}
        />
        <label className="field">
          <span>Peak hour intensity <b>{num(res?.params.peak_intensity_mm_hr_used, 0)} mm/hr</b></span>
          <input type="range" min="1" max={Math.max(1, params.rain_24h_mm)} step="1" disabled={params.rain_24h_mm < 1}
            value={Math.min(params.peak_intensity_mm_hr ?? res?.params.peak_intensity_mm_hr_used ?? 1, Math.max(1, params.rain_24h_mm))}
            onChange={(e) => set("peak_intensity_mm_hr")(Number(e.target.value))} />
          <small className="hint">
            {params.rain_24h_mm < 1
              ? "Set the 24-hour rainfall first: the worst hour is part of the day's rain."
              : "How much of the day's rain falls in the worst hour. A sharper burst overloads drains sooner."}
          </small>
        </label>
        <label className="field">
          <span>Drains choked by silt and garbage <b>{params.drain_blockage_pct}%</b></span>
          <input type="range" min="0" max="80" step="5" value={params.drain_blockage_pct}
            onChange={(e) => set("drain_blockage_pct")(Number(e.target.value))} />
        </label>
        <label className="field">
          <span>More built-up area than today <b>+{params.urbanization_pct}%</b></span>
          <input type="range" min="0" max="100" step="5" value={params.urbanization_pct}
            onChange={(e) => set("urbanization_pct")(Number(e.target.value))} />
        </label>
        <label className="toggle">
          <input type="checkbox" checked={params.wet_antecedent} onChange={(e) => set("wet_antecedent")(e.target.checked)} />
          <span>Lakes and ground already full from earlier rain <small className="hint">(more runoff once it rains)</small></span>
        </label>
        <label className="toggle">
          <input type="checkbox" checked={params.reservoir_release} onChange={(e) => set("reservoir_release")(e.target.checked)} />
          <span>Osman Sagar and Himayat Sagar gates opened into the Musi</span>
        </label>

        {params.reservoir_release && params.rain_24h_mm < 20 && (
          <p className="caution small">
            Risk on the Musi banks comes from the reservoir release, not local rain: released water floods the river even on a
            dry day in the city, as in September 2025. Untick the gates to see rain-only risk.
          </p>
        )}

        <div className="save">
          <input placeholder="Name this scenario" value={name} onChange={(e) => setName(e.target.value)} />
          <button className="btn" onClick={save} disabled={!name.trim()}>Save scenario</button>
        </div>
        {saved.length > 0 && (
          <table className="saved">
            <thead><tr><th>Saved</th><th>Rain</th><th>High+</th><th /></tr></thead>
            <tbody>
              {saved.map((x) => (
                <tr key={x.id}>
                  <td><button className="link" onClick={() => setParams({ ...DEFAULTS, ...x.params })}>{x.name}</button></td>
                  <td>{x.params.rain_24h_mm} mm</td>
                  <td>{x.summary.wards_high_or_above}</td>
                  <td><button className="link danger" onClick={() => remove(x.id)} aria-label={`Delete ${x.name}`}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="map-wrap">
        {err && <p className="error banner">{err}</p>}
        <RiskMap wards={wards} values={values} selected={sel} onSelect={setSel} valueLabel="Storm risk" format={(v) => pct(v)} />
        <Legend title={busy ? "Recalculating…" : "Risk in this storm"} />
      </section>

      <aside className="side">
        {sel ? (
          <WardPanel wardKey={sel} scenarioRow={rowFor(sel)} onClose={() => setSel(null)} />
        ) : s ? (
          <div className="panel">
            <h2>{s.wards_high_or_above} wards at high risk or worse</h2>
            {params.rain_24h_mm < 1 && !params.reservoir_release && (
              <p className="caution small">
                No rain in this scenario. Choked drains and saturated ground make flooding worse only once it rains:
                set the 24-hour rainfall to see their effect.
              </p>
            )}
            {params.rain_24h_mm >= 1 && s.wards_drain_overloaded === 0 && s.wards_high_or_above === 0 && (
              <p className="caution small">
                The drains cope with this storm: the Kirloskar Committee found Hyderabad's network holds up to about 120 mm a day.
                Raise the rainfall or the peak-hour intensity, or choke the drains with silt and garbage, to see where flooding starts.
              </p>
            )}
            <div className="bands" role="img" aria-label="Wards per risk band">
              {Object.entries(s.band_counts).map(([b, n]) => (
                <span key={b} style={{ flexGrow: n || 0.0001, background: BAND_COLOR[b] }} title={`${b}: ${n}`} />
              ))}
            </div>
            <ul className="band-list">
              {Object.entries(s.band_counts).map(([b, n]) => (
                <li key={b}><i style={{ background: BAND_COLOR[b] }} />{b}<b>{n}</b><span>{pct(n / total)}</span></li>
              ))}
            </ul>
            <dl className="facts">
              {Object.entries(s.high_by_mechanism).map(([m, n]) => (
                <span key={m} style={{ display: "contents" }}><dt>High+, mainly {MECH[m].short.toLowerCase()}</dt><dd>{n}</dd></span>
              ))}
              <dt>Average runoff</dt><dd>{num(s.mean_runoff_mm, 0)} mm</dd>
              <dt>Wards where drains overflow</dt><dd>{s.wards_drain_overloaded} of {total}</dd>
            </dl>
            <h3>Worst-hit wards</h3>
            <ol className="ranked">
              {s.top_wards.map((w) => (
                <li key={w.ward_key}>
                  <button onClick={() => setSel(w.ward_key)}>
                    <span>{w.ward_name}{w.dominant !== "none" && <em className="dom" style={{ color: MECH[w.dominant]?.color }}>{MECH[w.dominant]?.short}</em>}</span><strong>{pct(w.risk)}</strong>
                  </button>
                </li>
              ))}
            </ol>
            <h3>By zone</h3>
            <ul className="zones">
              {Object.entries(s.zone_mean_risk).map(([z, v]) => (
                <li key={z}><span>{z}</span><span className="zbar"><i style={{ width: pct(v) }} /></span><b>{pct(v)}</b></li>
              ))}
            </ul>
            <details className="more">
              <summary>How each flood type is modelled</summary>
              <ul className="notes small">
                {Object.entries(s.susceptibility_source).map(([m, v]) => <li key={m}><b>{MECH[m].short}:</b> {v}</li>)}
              </ul>
            </details>
          </div>
        ) : (
          <div className="panel"><p className="small">Running the first simulation…</p></div>
        )}
      </aside>
    </div>
  );
}
