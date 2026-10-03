import { MapContainer, TileLayer, GeoJSON, useMap } from "react-leaflet";
import { useEffect, useMemo } from "react";
import { colorFor } from "../theme";

function FitBounds({ data }) {
  const map = useMap();
  useEffect(() => {
    if (!data) return;
    import("leaflet").then((L) => {
      const b = L.geoJSON(data).getBounds();
      if (b.isValid()) map.fitBounds(b, { padding: [12, 12] });
    });
  }, [data, map]);
  return null;
}

export default function RiskMap({ wards, values, selected, onSelect, valueLabel = "value", format = (v) => v }) {
  const version = useMemo(() => Object.values(values || {}).reduce((a, b) => a + (b || 0), 0).toFixed(5) + (selected || ""), [values, selected]);

  const style = (f) => {
    const k = f.properties.ward_key;
    const on = k === selected;
    return {
      fillColor: colorFor(values?.[k]),
      fillOpacity: on ? 0.95 : 0.78,
      color: on ? "#1E2A2F" : "#F2F4F1",
      weight: on ? 2.5 : 0.8,
    };
  };

  const onEach = (f, layer) => {
    const k = f.properties.ward_key;
    layer.bindTooltip(
      `<strong>${f.properties.ward_name}</strong><br/>${valueLabel}: ${format(values?.[k])}`,
      { sticky: true, className: "ward-tip" }
    );
    layer.on({ click: () => onSelect?.(k) });
  };

  return (
    <MapContainer className="map" center={[17.39, 78.47]} zoom={11} zoomSnap={0.25} preferCanvas>
      {/* OpenStreetMap standard tiles: free, no API key. Greyed out in CSS so ward colours stay readable. */}
      <TileLayer
        className="basemap"
        url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        maxZoom={19}
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
      />
      <GeoJSON key={version} data={wards} style={style} onEachFeature={onEach} />
      <FitBounds data={wards} />
    </MapContainer>
  );
}
