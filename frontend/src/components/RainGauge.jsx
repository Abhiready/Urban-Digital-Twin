// A measuring-cylinder rain gauge: the storm size control for the simulator.
const MAX = 400;
const TICKS = [0, 50, 100, 150, 200, 250, 300, 350, 400];

export default function RainGauge({ value, onChange, marks = [] }) {
  const h = 260;
  const fill = Math.min(value, MAX) / MAX;
  return (
    <div className="gauge">
      <svg viewBox="0 0 120 300" className="gauge-svg" aria-hidden="true">
        <defs>
          <linearGradient id="water" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" stopColor="#3B7FA8" />
            <stop offset="1" stopColor="#1D5E7A" />
          </linearGradient>
          <clipPath id="tube"><rect x="34" y="20" width="44" height={h} rx="6" /></clipPath>
        </defs>
        <rect x="34" y="20" width="44" height={h} rx="6" className="tube" />
        <g clipPath="url(#tube)">
          <rect x="34" y={20 + h * (1 - fill)} width="44" height={h * fill} fill="url(#water)" className="water" />
          <path d={`M34 ${20 + h * (1 - fill)} q11 -4 22 0 t22 0`} fill="none" stroke="#9CC7DD" strokeWidth="1.5" className="water" />
        </g>
        {TICKS.map((t) => {
          const y = 20 + h * (1 - t / MAX);
          return (
            <g key={t}>
              <line x1="78" x2={t % 100 === 0 ? 90 : 85} y1={y} y2={y} className="tick" />
              {t % 100 === 0 && <text x="94" y={y + 4} className="tick-label">{t}</text>}
            </g>
          );
        })}
        {marks.map((m) => {
          const y = 20 + h * (1 - Math.min(m.mm, MAX) / MAX);
          return (
            <g key={m.label}>
              <line x1="24" x2="34" y1={y} y2={y} className="mark" />
              <circle cx="22" cy={y} r="2.5" className="mark-dot" />
            </g>
          );
        })}
      </svg>
      <div className="gauge-read">
        <output>{Math.round(value)}</output>
        <span>mm in 24 hours</span>
        <input
          type="range" min="0" max={MAX} step="5" value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          aria-label="Rainfall in 24 hours, millimetres"
        />
      </div>
    </div>
  );
}
