import React, { useState } from 'react';
import './App.css';

const FEATURES = [
  { key: 'N', label: 'Nitrogen (N)', unit: 'mg/kg', min: 0, max: 140, step: 1 },
  { key: 'P', label: 'Phosphorus (P)', unit: 'mg/kg', min: 0, max: 145, step: 1 },
  { key: 'K', label: 'Potassium (K)', unit: 'mg/kg', min: 0, max: 205, step: 1 },
  { key: 'temperature', label: 'Temperature', unit: '°C', min: 0, max: 50, step: 0.1 },
  { key: 'humidity', label: 'Humidity', unit: '%', min: 0, max: 100, step: 0.1 },
  { key: 'ph', label: 'Soil pH', unit: '', min: 0, max: 14, step: 0.1 },
  { key: 'rainfall', label: 'Rainfall', unit: 'mm', min: 0, max: 300, step: 1 },
];

const PRESETS = {
  Punjab: { N:80, P:40, K:40, temperature:22, humidity:60, ph:7.2, rainfall:50 },
  Kerala: { N:50, P:40, K:50, temperature:28, humidity:85, ph:5.8, rainfall:250 },
  Rajasthan: { N:30, P:20, K:20, temperature:35, humidity:25, ph:8.0, rainfall:25 },
  Coorg: { N:60, P:50, K:60, temperature:22, humidity:80, ph:6.0, rainfall:200 },
};

const DEFAULT_INPUTS = { N:60, P:50, K:50, temperature:25, humidity:70, ph:6.5, rainfall:100 };

export default function App() {
  const [inputs, setInputs] = useState(DEFAULT_INPUTS);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [tab, setTab] = useState('predict');

  const handleSlider = (key, value) =>
    setInputs(prev => ({ ...prev, [key]: parseFloat(value) }));

  const loadPreset = (name) => setInputs(PRESETS[name]);

  const handleSubmit = async () => {
    setLoading(true);
    setError('');
    setResults([]);
    try {
      const res = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(inputs),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || 'API error');
      }
      const data = await res.json();
      setResults(data.predictions);
    } catch (e) {
      setError(e.message.includes('fetch')
        ? 'Cannot reach Flask server. Run: python app.py'
        : e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>🌾 Crop Recommendation System</h1>
        <p>Enter soil and climate parameters to get ML-powered crop suggestions</p>
        <div className="tabs">
          <button onClick={() => setTab('predict')} className={tab === 'predict' ? 'active' : ''}>Predict</button>
          <button onClick={() => setTab('about')} className={tab === 'about' ? 'active' : ''}>About</button>
        </div>
      </header>

      {tab === 'predict' && (
        <main className="main">
          <section className="presets">
            <h3>Regional Presets</h3>
            {Object.keys(PRESETS).map(name => (
              <button key={name} onClick={() => loadPreset(name)} className="preset-btn">{name}</button>
            ))}
          </section>

          <section className="sliders">
            {FEATURES.map(f => (
              <div key={f.key} className="slider-row">
                <label>{f.label}</label>
                <input type="range" min={f.min} max={f.max} step={f.step}
                  value={inputs[f.key]}
                  onChange={e => handleSlider(f.key, e.target.value)} />
                <span>{inputs[f.key]} {f.unit}</span>
              </div>
            ))}
          </section>

          <button className="submit-btn" onClick={handleSubmit} disabled={loading}>
            {loading ? 'Predicting...' : 'Recommend Crop'}
          </button>

          {error && <div className="error-box"><p>⚠️ {error}</p></div>}

          {results.length > 0 && (
            <section className="results">
              <h2>Recommendations</h2>
              {results.map((r, i) => (
                <div key={r.crop} className={`result-card ${i === 0 ? 'best' : ''}`}>
                  {i === 0 && <span className="badge">⭐ Best Match</span>}
                  <h3>{r.crop}</h3>
                  <div className="bar-bg">
                    <div className="bar-fill" style={{ width: r.confidence + '%' }} />
                  </div>
                  <p>{r.confidence.toFixed(1)}% confidence</p>
                </div>
              ))}
            </section>
          )}
        </main>
      )}

      {tab === 'about' && (
        <main className="main about">
          <h2>About This Project</h2>
          <p>Developed by Prisha Kalra for AIML260 Practicum, GGSIPU East Delhi Campus, Academic Year 2024–25.</p>
          <h3>Course Outcome Mapping</h3>
          <table>
            <tbody>
              <tr><td>CO1</td><td>Problem formulation and system design</td></tr>
              <tr><td>CO2</td><td>ML algorithms and evaluation metrics</td></tr>
              <tr><td>CO3</td><td>Innovative full-stack web application</td></tr>
              <tr><td>CO4</td><td>Real-world deployment on agricultural data</td></tr>
            </tbody>
          </table>
        </main>
      )}
    </div>
  );
}