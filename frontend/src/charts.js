import {
  Chart, CategoryScale, LinearScale, BarElement, LineElement, PointElement,
  Tooltip, Legend, Filler,
} from "chart.js";
import { C } from "./theme";

Chart.register(CategoryScale, LinearScale, BarElement, LineElement, PointElement, Tooltip, Legend, Filler);
Chart.defaults.font.family = "'Atkinson Hyperlegible', system-ui, sans-serif";
Chart.defaults.color = C.muted;
Chart.defaults.borderColor = "rgba(30,42,47,0.08)";
Chart.defaults.plugins.legend.labels.boxWidth = 12;
