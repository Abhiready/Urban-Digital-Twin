import { MECH, num } from "../theme";

export default function TargetSwitch({ targets, value, onChange, hide = [] }) {
  return (
    <div className="tswitch" role="radiogroup" aria-label="Flood type">
      {targets.trained.filter((t) => !hide.includes(t.id)).map((t) => (
        <button
          key={t.id}
          role="radio"
          aria-checked={value === t.id}
          className={value === t.id ? "on" : ""}
          onClick={() => onChange(t.id)}
          title={`${t.n_positive} labelled wards, cross-validated ROC-AUC ${num(t.cv_roc_auc.mean, 2)}`}
        >
          {MECH[t.id]?.short || t.label}
          <span>AUC {num(t.cv_roc_auc.mean, 2)}</span>
        </button>
      ))}
      {targets.skipped.filter((t) => !hide.includes(t.id)).map((t) => (
        <button key={t.id} disabled title={t.reason}>
          {MECH[t.id]?.short || t.label}
          <span>too few labels</span>
        </button>
      ))}
    </div>
  );
}
