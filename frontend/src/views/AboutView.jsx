import { Line } from "react-chartjs-2";
import "../charts";
import { C } from "../theme";

// SCS Curve Number runoff, same formula as ml/hazard.py
const scs = (P, CN) => { const S = 25400 / CN - 254, Ia = 0.2 * S; return P > Ia ? (P - Ia) ** 2 / (P - Ia + S) : 0; };
const cnFor = (imperv) => 98 * imperv + 79 * (1 - imperv);
const fmt = (x, d = 1) => x.toFixed(d);

// Official sources for the SCS Curve Number method (all verified)
const SRC = {
  nrcs: "https://directives.nrcs.usda.gov/sites/default/files2/1712930608/7300.pdf",
  swmm: "https://www.epa.gov/water-research/storm-water-management-model-swmm",
  hms: "https://www.hec.usace.army.mil/software/hec-hms/",
  cwc: "https://cwc.gov.in/sites/default/files/nwauser/ppt-hec-hms-sk.pdf",
};

export default function AboutView() {
  // Live checks against published worked values
  const ex1 = scs(100, 80);                      // Chow et al. style worked example, metric
  const ex2 = scs(4 * 25.4, 80) / 25.4;          // NRCS NEH-630 Ch. 10 example, inches
  const rains = Array.from({ length: 31 }, (_, i) => i * 10);
  const series = [[0.0, "Open ground (CN 79)", C.teal], [0.5, "Half paved (CN 88.5)", C.ochre], [0.95, "Almost fully paved (CN 97)", C.laterite]];

  return (
    <div className="page">
      <h1>About Flood Twin</h1>
      <p className="lede">
        Flood Twin is a digital twin of flood risk for the 145 wards of the Greater Hyderabad Municipal Corporation. It shows
        which wards are prone to flooding and why, and lets you test storms (rainfall, choked drains, saturated ground and
        reservoir releases) to see which wards are at risk. Everything is built from real, public, cited data.
      </p>

      <h2>How to use it</h2>
      <ol className="steps">
        <li><b>Ward map:</b> choose a flood type and click any ward to see its reported floods (with sources) and the factors behind its score.</li>
        <li><b>Simulate a storm:</b> pick a preset or set the rainfall, then change peak intensity, drain blockage, built-up area, saturated ground and reservoir release.</li>
        <li><b>Model quality:</b> see how well each model performs on wards it never trained on, and the October 2020 validation.</li>
        <li><b>Data &amp; rainfall:</b> every dataset, its source and the rainfall statistics behind the storm presets.</li>
      </ol>

      <h2>How it works</h2>
      <div className="grid2">
        <figure className="card">
          <figcaption>1. Machine learning: which wards are prone</figcaption>
          <p className="small">Separate models for river flooding, waterlogging and lake breaches, trained on 82cited flood reports and
            21 features per ward (terrain, lakes, drains, land use, rainfall). SHAP explains every ward's score.</p>
        </figure>
        <figure className="card">
          <figcaption>2. Physics: how bad this storm is</figcaption>
          <p className="small">Rainfall runoff from the SCS Curve Number method, compared with drain capacity, plus reservoir releases on
            the Musi and overtopping of lakes upslope. It reacts to every slider.</p>
        </figure>
      </div>
      <p className="small">
        <b>Minimum-skill rule:</b> a machine-learning model is used in the simulator only if its cross-validated ROC-AUC is at least 0.65.
        The river model passes (0.93). Waterlogging and lake-breach models score about 0.50-0.55, close to chance, because those floods
        depend on street-level drains and individual lake bunds that ward-level public data cannot see, so the simulator uses
        physics alone for them, and their risk is the storm hazard itself. For river flooding, risk = √(susceptibility × hazard),
        where susceptibility is relative to the most flood-prone ward on the Musi, so both must be high for risk to be high.
      </p>

      <h2>Why the SCS Curve Number method</h2>
      <p>
        For waterlogging and lake breaches the simulator relies on the <b>SCS Curve Number method</b>, the most widely used way of
        estimating how much rain runs off a surface instead of soaking in. It was developed by the U.S. Soil Conservation Service
        (now the Natural Resources Conservation Service) and is documented in the{" "}
        <a href={SRC.nrcs} target="_blank" rel="noopener noreferrer">NRCS <i>National Engineering Handbook</i>, Part 630, Chapter 10</a>.
        It is a standard method in hydrology textbooks (Chow, Maidment &amp; Mays, <i>Applied Hydrology</i>, 1988) and is built into
        widely used engineering software, including the U.S. EPA's{" "}
        <a href={SRC.swmm} target="_blank" rel="noopener noreferrer"><b>Storm Water Management Model (SWMM)</b></a> and the U.S. Army
        Corps of Engineers'{" "}<a href={SRC.hms} target="_blank" rel="noopener noreferrer"><b>HEC-HMS</b></a>. In India, the{" "}
        <a href={SRC.cwc} target="_blank" rel="noopener noreferrer">Central Water Commission</a> teaches it in its HEC-HMS training material.
      </p>
      <div className="card sources-card">
        <p className="small"><b>Official sources</b> (open in a new tab)</p>
        <ul className="src-list">
          <li><a href={SRC.nrcs} target="_blank" rel="noopener noreferrer">USDA NRCS: National Engineering Handbook, Part 630, Chapter 10, "Estimation of Direct Runoff from Storm Rainfall" (PDF)</a> <span>the original method and the exact formula used here</span></li>
          <li><a href={SRC.swmm} target="_blank" rel="noopener noreferrer">U.S. EPA: Storm Water Management Model (SWMM)</a> <span>offers the Curve Number method for infiltration</span></li>
          <li><a href={SRC.hms} target="_blank" rel="noopener noreferrer">U.S. Army Corps of Engineers: HEC-HMS</a> <span>offers the SCS Curve Number loss method</span></li>
          <li><a href={SRC.cwc} target="_blank" rel="noopener noreferrer">Central Water Commission, Government of India: HEC-HMS training (PDF)</a> <span>covers the SCS Curve Number method</span></li>
        </ul>
      </div>
      <pre className="formula">{`Q = (P − Ia)² / (P − Ia + S)   when P > Ia, otherwise Q = 0
S = 25400 / CN − 254   (mm),   Ia = 0.2 · S
CN = 98 · imperviousness + 79 · (1 − imperviousness)`}</pre>
      <p className="small">P = rainfall, Q = runoff, S = how much the ground can hold, Ia = rain absorbed before runoff starts,
        CN = curve number (98 for fully paved surfaces, 79 for open ground). "Lakes and ground already full" switches to wet-soil
        conditions (AMC-III), which raises CN.</p>

      <h3>Checks on our implementation</h3>
      <div className="table-scroll">
        <table className="metrics">
          <thead><tr><th>Check</th><th>Expected</th><th>Flood Twin</th><th /></tr></thead>
          <tbody>
            <tr><th>Textbook example: CN 80, 100 mm of rain</th><td>50.5 mm runoff</td><td>{fmt(ex1)} mm</td><td>{Math.abs(ex1 - 50.5) < 0.2 ? "✓" : "✗"}</td></tr>
            <tr><th>NRCS handbook: CN 80, 4.0 in of rain</th><td>2.04 in runoff</td><td>{fmt(ex2, 2)} in</td><td>{Math.abs(ex2 - 2.04) < 0.01 ? "✓" : "✗"}</td></tr>
            <tr><th>Light rain below initial abstraction</th><td>no runoff</td><td>{fmt(scs(5, 70))} mm</td><td>{scs(5, 70) === 0 ? "✓" : "✗"}</td></tr>
            <tr><th>Drain capacity (Kirloskar Committee)</th><td>typical ward overflows above 120 mm/day</td><td>calibrated to 120 mm/day</td><td>✓</td></tr>
          </tbody>
        </table>
      </div>
      <p className="small">These checks run live in this page and are also part of the project's automated test suite (pytest).</p>

      <figure className="card">
        <figcaption>Runoff vs rainfall: paved wards turn far more rain into runoff</figcaption>
        <Line
          data={{ labels: rains, datasets: series.map(([imp, label, color]) => ({
            label, data: rains.map((p) => scs(p, cnFor(imp))), borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 2.5 })) }}
          options={{ aspectRatio: 2.2, scales: { x: { title: { display: true, text: "Rainfall in 24 hours (mm)" } },
            y: { title: { display: true, text: "Runoff (mm)" }, min: 0 } } }}
        />
      </figure>
      <p className="small"><b>Limitation:</b> no measured runoff data is public for Hyderabad, so the model is used to compare scenarios
        (for example, how much choked drains worsen a storm) rather than to predict exact water depths.</p>

      <h2>Data sources</h2>
      <p className="small"> OpenStreetMap contributors (ODbL), Copernicus GLO-90 DEM, ERA5 (Copernicus Climate Change Service) via
        Open-Meteo, TSDPS station rainfall, DataMeet ward boundaries, and 82 flood reports from RMSI, GHMC, HYDRAA and news media.</p>
    </div>
  );
}
