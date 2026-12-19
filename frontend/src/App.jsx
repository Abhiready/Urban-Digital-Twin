import { useEffect, useState } from "react";
import { api } from "./api";
import MapView from "./views/MapView.jsx";
import SimulateView from "./views/SimulateView.jsx";
import ModelView from "./views/ModelView.jsx";
import DataView from "./views/DataView.jsx";
import AboutView from "./views/AboutView.jsx";
import SetupNotice from "./components/SetupNotice.jsx";

const VIEWS = [
  { id: "map", label: "Ward map", hint: "Which wards are flood-prone, and why" },
  { id: "simulate", label: "Simulate a storm", hint: "What if it rains this hard?" },
  { id: "model", label: "Model quality", hint: "How well the predictions hold up" },
  { id: "data", label: "Data & rainfall", hint: "Where every number comes from" },
  { id: "about", label: "About", hint: "What this is and how it works" },
];

export default function App() {
  const [view, setView] = useState("map");
  const [health, setHealth] = useState(null);
  const [wards, setWards] = useState(null);
  const [targets, setTargets] = useState(null);
  const [error, setError] = useState(null);

  const load = async () => {
    setError(null);
    try {
      const h = await api.health();
      setHealth(h);
      if (h.data_ready) {
        const [w, t] = await Promise.all([api.wards(), api.targets()]);
        setWards(w);
        setTargets(t);
      }
    } catch (e) {
      setError(e.message);
    }
  };
  useEffect(() => { load(); }, []);

  return (
    <div className="shell">
      <aside className="rail">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 4c5 7.5 8.5 11.8 8.5 16a8.5 8.5 0 0 1-17 0C7.5 15.8 11 11.5 16 4z" /></svg>
          <div>
            <strong>Flood Twin</strong>
            <span>Greater Hyderabad</span>
          </div>
        </div>
        <nav>
          {VIEWS.map((v) => (
            <button key={v.id} className={view === v.id ? "nav on" : "nav"} onClick={() => setView(v.id)}>
              <span className="nav-label">{v.label}</span>
              <span className="nav-hint">{v.hint}</span>
            </button>
          ))}
        </nav>
        <div className="rail-foot">
          <p><b>Data:</b> 145 GHMC wards · 82 cited flood reports · ERA5 rainfall 1991–2026 · OpenStreetMap · Copernicus DEM</p>
          <p>Capstone Project-II, Woxsen University, 2026–27</p>
        </div>
      </aside>
      <main className="stage">
        {error && <SetupNotice kind="offline" message={error} onRetry={load} />}
        {!error && health && !health.data_ready && <SetupNotice kind="pipeline" missing={health.missing} onRetry={load} />}
        {!error && health?.data_ready && wards && targets && (
          <>
            {view === "map" && <MapView initialWards={wards} targets={targets} />}
            {view === "simulate" && <SimulateView wards={wards} />}
            {view === "model" && <ModelView targets={targets} wards={wards} />}
            {view === "data" && <DataView />}
            {view === "about" && <AboutView />}
          </>
        )}
        {!error && !health && <div className="loading">Connecting to the API…</div>}
      </main>
    </div>
  );
}
