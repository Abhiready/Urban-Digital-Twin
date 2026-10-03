import { C, num } from "../theme";

export default function ShapBars({ explanation, limit = 8 }) {
  if (!explanation) return null;
  const items = explanation.contributions.slice(0, limit);
  const max = Math.max(...items.map((d) => Math.abs(d.shap)), 1e-6);
  return (
    <div className="shap">
      {items.map((d) => {
        const w = (Math.abs(d.shap) / max) * 50;
        const up = d.shap > 0;
        return (
          <div className="shap-row" key={d.feature} title={`SHAP ${d.shap > 0 ? "+" : ""}${d.shap.toFixed(4)} (${explanation.output_scale})`}>
            <div className="shap-label">
              {d.label}
              <span>{num(d.value, d.value < 10 ? 2 : 0)}</span>
            </div>
            <div className="shap-track">
              <span className="shap-axis" />
              <span
                className="shap-bar"
                style={{
                  width: `${w}%`,
                  left: up ? "50%" : `${50 - w}%`,
                  background: up ? C.laterite : C.teal,
                }}
              />
            </div>
          </div>
        );
      })}
      <p className="shap-key">
        <i style={{ background: C.laterite }} /> pushes risk up <i style={{ background: C.teal }} /> pulls risk down
      </p>
    </div>
  );
}
