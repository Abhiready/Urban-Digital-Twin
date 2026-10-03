import { RAMP } from "../theme";

export default function Legend({ title }) {
  return (
    <div className="legend">
      <span className="legend-title">{title}</span>
      <div className="legend-row">
        {RAMP.map((r) => (
          <span key={r.name} className="legend-item">
            <i style={{ background: r.color }} />
            {r.name}
          </span>
        ))}
      </div>
    </div>
  );
}
