import { useEffect, useState, ChangeEvent } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FileSearch,
  HelpCircle,
  Image as ImageIcon,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react';
import type {
  AuxiliaryControlResponse,
  DemoPreset,
  ExperimentsSummary,
  HealthResponse,
  ModelComparisonRow,
  PairPredictionResponse,
} from './types';

const API_BASE = import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/+$/, '') ||
  (import.meta.env.DEV ? '/api' : '');
const demo = !API_BASE;
const figures = demo ? '/examples/figures' : API_BASE + '/experiments/figure';

async function request(url: string, options?: RequestInit) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout(60000) });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail :
      body?.detail?.[0]?.msg || 'Request failed (HTTP ' + response.status + ')');
  }
  return response;
}

type TabKey = 'analyzer' | 'experiments' | 'verification';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('analyzer');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<DemoPreset[]>([]);
  const [experiments, setExperiments] = useState<ExperimentsSummary | null>(null);

  // Analyzer form state
  const [caption, setCaption] = useState('');
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [thresholdOverride, setThresholdOverride] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PairPredictionResponse | null>(null);

  // Auxiliary unimodal state (strictly separated from pair verdict)
  const [auxResult, setAuxResult] = useState<AuxiliaryControlResponse | null>(null);
  const [auxLoading, setAuxLoading] = useState(false);

  // Protocol toggle in Experiments tab
  const [selectedProto, setSelectedProto] = useState<'protocol_b' | 'protocol_a'>('protocol_b');

  const [examples, setExamples] = useState<Record<string, PairPredictionResponse>>({});
  const busy = loading || auxLoading;

  useEffect(() => () => {
    if (imagePreviewUrl?.startsWith('blob:')) URL.revokeObjectURL(imagePreviewUrl);
  }, [imagePreviewUrl]);

  useEffect(() => {
    if (demo) {
      request('/examples/demo.json').then(r => r.json()).then(data => {
        setExamples(data.results);
        setHealth(data.health);
        setPresets(data.presets);
      }).catch(() => setApiError('Could not load examples. Please reload the page.'));
      request('/examples/summary.json').then(r => r.json()).then(setExperiments)
        .catch(() => setExperiments(null));
      return;
    }
    request(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth(null));

    request(`${API_BASE}/presets`)
      .then((r) => r.json())
      .then((data) => setPresets(data.presets || []))
      .catch(() => setPresets([]));

    request(`${API_BASE}/experiments/summary`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => setExperiments(data))
      .catch(() => setExperiments(null));
  }, []);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] || null;
    if (file && file.size > 10 * 1024 * 1024) {
      e.target.value = '';
      setApiError('Select an image up to 10 MB.');
      return;
    }
    setAuxResult(null);
    setImageFile(file);
    setPrediction(null);
    setApiError(null);
    if (file) {
      setImagePreviewUrl(URL.createObjectURL(file));
    } else {
      setImagePreviewUrl(null);
    }
  };

  const applyPreset = async (preset: DemoPreset) => {
    setApiError(null);
    setPrediction(null);
    setAuxResult(null);
    setCaption(preset.caption);
    setThresholdOverride('');
    setImageFile(null);
    setImagePreviewUrl(null);
    if (demo) {
      setImagePreviewUrl('/examples/images/' + preset.image_file);
      setPrediction(examples[preset.id]);
      return;
    }
    setLoading(true);
    try {
      const resp = await request(`${API_BASE}${preset.image_url}`);
      const blob = await resp.blob();
      const f = new File([blob], preset.image_file, { type: blob.type || 'image/jpeg' });
      setImageFile(f);
      setImagePreviewUrl(URL.createObjectURL(f));
    } catch {
      setApiError('Failed to fetch preset image from API.');
    } finally {
      setLoading(false);
    }
  };

  const runPairPredict = async (overrideCaption?: string | null, overrideFile?: File | null) => {
    setLoading(true);
    setApiError(null);
    setPrediction(null);
    try {
      const fd = new FormData();
      const textToSend = overrideCaption === undefined ? caption : (overrideCaption ?? '');
      const fileToSend = overrideFile === undefined ? imageFile : overrideFile;

      if (textToSend.trim().length > 0) {
        fd.append('text', textToSend);
      }
      if (fileToSend) {
        fd.append('image', fileToSend);
      }
      if (thresholdOverride.trim() !== '') {
        fd.append('threshold', thresholdOverride.trim());
      }

      const resp = await request(`${API_BASE}/predict`, { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        setApiError(data.detail || `HTTP ${resp.status} validation error`);
      } else {
        setPrediction(data);
      }
    } catch (err) {
      setApiError(`Network error calling FastAPI backend: ${String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  const runAuxiliaryTextOnly = async () => {
    if (!caption.trim()) {
      setApiError('Enter a caption before calling the auxiliary text-only control.');
      return;
    }
    setAuxLoading(true);
    setApiError(null);
    try {
      const resp = await request(`${API_BASE}/predict/text-only`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: caption }),
      });
      const data = await resp.json();
      if (!resp.ok) setApiError(data.detail || 'Text-only control failed');
      else setAuxResult(data);
    } catch (err) {
      setApiError(String(err));
    } finally {
      setAuxLoading(false);
    }
  };

  const runAuxiliaryImageOnly = async () => {
    if (!imageFile) {
      setApiError('Upload or select an image before calling the auxiliary image-only control.');
      return;
    }
    setAuxLoading(true);
    setApiError(null);
    try {
      const fd = new FormData();
      fd.append('image', imageFile);
      const resp = await request(`${API_BASE}/predict/image-only`, { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) setApiError(data.detail || 'Image-only control failed');
      else setAuxResult(data);
    } catch (err) {
      setApiError(String(err));
    } finally {
      setAuxLoading(false);
    }
  };

  const testCorruptUploadTC04 = async () => {
    const fakeTxtFile = new File(['not a real image payload'], 'corrupt_fake.png', { type: 'image/png' });
    await runPairPredict('Test caption with corrupt upload', fakeTxtFile);
  };

  const fmtStat = (s?: { mean: number; std: number }) =>
    s ? `${(s.mean * 100).toFixed(1)}% ± ${(s.std * 100).toFixed(1)}` : '—';

  const activeRows: ModelComparisonRow[] = experiments
    ? selectedProto === 'protocol_b'
      ? experiments.protocol_b_comparison
      : experiments.protocol_a_comparison
    : [];

  return (
    <div className="app-shell">
      <header className="top-header">
        <div>
          <h1>Multimodal Text-Image Consistency Detector</h1>
          <p>
            Supervised CLIP pair-consistency estimation with temperature-scaled calibration,
            incomplete-input abstention, and leakage-audited Protocol A vs Protocol B evaluation.
          </p>
        </div>
        <div className="status-pill">
          <span className={`status-dot ${health?.ready ? 'ok' : 'err'}`} />
          <span>
            {demo ? "Recorded examples" : health?.ready
              ? `API Ready · ${health.device_name} · T=${health.calibration_temperature ?? '—'}`
              : 'API Disconnected / Checkpoint Pending'}
          </span>
        </div>
      </header>

      <nav className="nav-tabs">
        <button
          className={`tab-btn ${activeTab === 'analyzer' ? 'active' : ''}`}
          onClick={() => setActiveTab('analyzer')}
        >
          <FileSearch size={16} /> Pair Consistency Analyzer
        </button>
        <button
          className={`tab-btn ${activeTab === 'experiments' ? 'active' : ''}`}
          onClick={() => setActiveTab('experiments')}
        >
          <BarChart3 size={16} /> Benchmarks, Calibration &amp; Audit
        </button>
        <button
          className={`tab-btn ${activeTab === 'verification' ? 'active' : ''}`}
          onClick={() => setActiveTab('verification')}
        >
          <ShieldCheck size={16} /> System &amp; TC-01..TC-07
        </button>
      </nav>

      {activeTab === 'analyzer' && (
        <>
          <div className="grid-2">
            <div className="card">
              <h2>1. {demo ? "Choose a recorded example" : "Submit Caption & Visual Evidence"}</h2>
              {demo && <p>These results were computed with the trained model. Custom uploads and live analysis require a connected inference API.</p>}
              <fieldset disabled={busy} style={{border: 0, padding: 0, margin: 0, minWidth: 0}}>
              {presets.length > 0 && (
                <>
                  <span className="label">Try a caption and image</span>
                  <div className="preset-chips">
                    {presets.map((p) => (
                      <button key={p.id} className="chip" onClick={() => applyPreset(p)}>
                        {p.title}
                      </button>
                    ))}
                  </div>
                </>
              )}

              <p style={{fontSize: '0.86rem', color: 'var(--text-muted)'}}>
                This score measures how well the caption fits the image. A photo alone cannot confirm a location, date or earthquake magnitude.
              </p>
              <label className="label" htmlFor="caption-input">
                News Caption / Claim Text
              </label>
              <textarea
                id="caption-input"
                className="textarea"
                placeholder="Enter a news caption or social claim..."
                value={caption} readOnly={demo} maxLength={4096}
                onChange={(e) => { setCaption(e.target.value); setPrediction(null); setAuxResult(null); }}
              />
              {!demo && <>
              <div style={{ marginTop: 14 }}>
                <label className="label">Paired Image (.jpg, .png, .webp)</label>
                <label className="upload-box" style={{ display: 'block' }}>
                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    style={{ display: 'none' }}
                    onChange={handleFileChange}
                  />
                  <Upload size={20} style={{ marginBottom: 4, color: '#1d4ed8' }} />
                  <div style={{ fontSize: '0.88rem', fontWeight: 600 }}>
                    {imageFile ? imageFile.name : 'Click to upload an image file'}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: '#64748b' }}>
                    Validated on backend for magic headers, RGB decodability, and size ≤ 10 MB
                  </div>
                </label>
              </div>

              <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                <div>
                  <label className="label" htmlFor="thresh-override" style={{ marginBottom: 2 }}>
                    Optional Probability Threshold Override
                  </label>
                  <input
                    id="thresh-override"
                    type="number"
                    min="0.05"
                    max="0.95"
                    step="0.01"
                    placeholder={String(health?.decision_threshold ?? 'auto')}
                    value={thresholdOverride}
                    onChange={(e) => { setThresholdOverride(e.target.value); setPrediction(null); }}
                    style={{
                      padding: '7px 10px',
                      borderRadius: 8,
                      border: '1px solid #cbd5e1',
                      width: 130,
                      fontFamily: 'var(--mono)',
                    }}
                  />
                </div>
              </div>

              <div className="btn-row">
                <button
                  className="btn btn-primary"
                  disabled={loading}
                  onClick={() => runPairPredict()}
                >
                  <Sparkles size={16} />
                  {loading ? 'Evaluating Pair...' : 'Assess Pair Consistency'}
                </button>
                <button
                  className="btn btn-secondary"
                  disabled={loading}
                  onClick={() => {
                    setCaption('');
                    setImageFile(null);
                    setImagePreviewUrl(null);
                    setPrediction(null);
                    setAuxResult(null);
                    setApiError(null);
                  }}
                >
                  Clear
                </button>
              </div>

              <div style={{ marginTop: 14, paddingTop: 12, borderTop: '1px solid var(--border)' }}>
                <span className="label">Incomplete-Input &amp; Validation Tests (TC-02, TC-03, TC-04)</span>
                <div className="btn-row" style={{ marginTop: 6 }}>
                  <button
                    className="chip"
                    onClick={() => runPairPredict(caption || 'Sample caption without image', null)}
                  >
                    TC-02: Caption Only (No Image)
                  </button>
                  <button
                    className="chip"
                    onClick={() => runPairPredict('', imageFile)}
                  >
                    TC-03: Image Only (No Caption)
                  </button>
                  <button className="chip" onClick={testCorruptUploadTC04}>
                    TC-04: Corrupt Upload Rejection
                  </button>
                </div>
              </div>
              </>}
              </fieldset>
            </div>

            <div className="card">
              <h2>2. Visual Preview &amp; Pair Assessment</h2>
              {imagePreviewUrl ? (
                <img src={imagePreviewUrl} alt="Submitted preview" className="preview-img" />
              ) : (
                <div
                  style={{
                    height: 220,
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: 'var(--surface-alt)',
                    border: '1px solid var(--border)',
                    borderRadius: 10,
                    color: 'var(--text-muted)',
                  }}
                >
                  <ImageIcon size={28} />
                  <span style={{ fontSize: '0.86rem', marginTop: 6 }}>No image currently selected</span>
                </div>
              )}

              {apiError && (
                <div className="verdict-banner red" style={{ marginTop: 16 }}>
                  <AlertTriangle size={20} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Validation Error Rejected Input (HTTP 4xx)</strong>
                    <div style={{ fontSize: '0.86rem', marginTop: 2 }}>{apiError}</div>
                  </div>
                </div>
              )}

              {prediction && (
                <div style={{ marginTop: 16 }}>
                  <div className={`verdict-banner ${prediction.status_color}`}>
                    {prediction.status_color === 'green' && <CheckCircle2 size={22} style={{ flexShrink: 0 }} />}
                    {prediction.status_color === 'red' && <ShieldAlert size={22} style={{ flexShrink: 0 }} />}
                    {prediction.status_color === 'amber' && <HelpCircle size={22} style={{ flexShrink: 0 }} />}
                    <div>
                      <div style={{ fontSize: '1.05rem', fontWeight: 700 }}>{prediction.verdict}</div>
                      <div style={{ fontSize: '0.82rem', marginTop: 2 }}>
                        Version: <span className="mono">{prediction.model_version}</span> · Model:{' '}
                        <span className="mono">{prediction.model_id}</span> · Latency:{' '}
                        <span className="mono">{prediction.latency_ms} ms</span>
                      </div>
                    </div>
                  </div>

                  {!prediction.abstained && (
                    <div className="metrics-grid">
                      <div className="metric-box">
                        <div className="k">Calibrated P(Mismatch)</div>
                        <div className="v">
                          {((prediction.calibrated_mismatch_probability ?? 0) * 100).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: '0.74rem', color: '#64748b' }}>
                          Raw: {((prediction.uncalibrated_mismatch_probability ?? 0) * 100).toFixed(1)}% (T={prediction.temperature})
                        </div>
                      </div>
                      <div className="metric-box">
                        <div className="k">CLIP Cosine s(t, v)</div>
                        <div className="v">{prediction.cosine_similarity?.toFixed(4)}</div>
                        <div style={{ fontSize: '0.74rem', color: '#64748b' }}>
                          Val cutoff τ={prediction.cosine_threshold_tau}
                        </div>
                      </div>
                      <div className="metric-box">
                        <div className="k">Decision Threshold</div>
                        <div className="v">{((prediction.decision_threshold ?? 0.5) * 100).toFixed(1)}%</div>
                        <div style={{ fontSize: '0.74rem', color: '#64748b' }}>
                          Uncertain: [{prediction.uncertain_band?.[0]}, {prediction.uncertain_band?.[1]}]
                        </div>
                      </div>
                      <div className="metric-box">
                        <div className="k">Topic Context</div>
                        <div className="v" style={{ fontSize: '0.92rem', fontFamily: 'inherit' }}>
                          {prediction.image_topic}
                        </div>
                        <div style={{ fontSize: '0.74rem', color: '#64748b' }}>
                          Caption: {prediction.headline_topic}
                        </div>
                      </div>
                    </div>
                  )}

                  <div className="notice-box">
                    <strong>Interpretation Caveat:</strong> {prediction.interpretation_notice}
                    {prediction.checkpoint_sha256 && (
                      <div className="mono" style={{ fontSize: '0.74rem', marginTop: 6 }}>
                        Checkpoint SHA-256: {prediction.checkpoint_sha256.slice(0, 16)}…
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Strictly Separated Auxiliary Diagnostic Controls */}
          {!demo && <div className="card aux-panel">
            <h3>Auxiliary Unimodal Shortcut Controls (Diagnostic Research Endpoints Only)</h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: 0 }}>
              Per Report Section 4.7 &amp; 4.11, text-only and image-only models diagnose benchmark
              dataset shortcuts and are <strong>strictly separated</strong> from pair-consistency verdicts.
            </p>
            <div className="btn-row">
              <button className="btn btn-secondary" disabled={busy} onClick={runAuxiliaryTextOnly}>
                Run Auxiliary Text-Only Control (/predict/text-only)
              </button>
              <button className="btn btn-secondary" disabled={busy} onClick={runAuxiliaryImageOnly}>
                Run Auxiliary Image-Only Control (/predict/image-only)
              </button>
            </div>
            {auxResult && (
              <div className="notice-box" style={{ marginTop: 12, background: '#fff' }}>
                <div>
                  <strong>Mode:</strong> <span className="mono">{auxResult.mode}</span> ·{' '}
                  <strong>Dataset-Prior Risk:</strong>{' '}
                  <span className="mono">{(auxResult.predicted_mismatch_risk * 100).toFixed(1)}%</span> ·{' '}
                  <span>{auxResult.predicted_label_name}</span>
                </div>
                <div style={{ marginTop: 4, color: '#b45309' }}>{auxResult.warning_notice}</div>
              </div>
            )}
          </div>}
        </>
      )}

      {activeTab === 'experiments' && (
        <div>
          {health?.bundle_version === '3.1.0' && (
            <div className="card" style={{marginBottom: 20}}>
              <h2>Current model · v3.1.0</h2>
              <p>Training grew from 2,802 to 11,298 pairs. On the same 598 held-out pairs, binary accuracy rose from 80.77% to 85.45% and macro F1 from 0.8055 to 0.8544.</p>
              <p>The interface marked 87 pairs uncertain. It flagged 19 of 299 matching pairs as mismatched and 221 of 299 mismatches correctly.</p>
              <strong>The tables and figures below describe the original 4,000-pair benchmark.</strong>
            </div>
          )}
          {!experiments ? (
            <div className="card">
              <p>Experiment results summary not loaded. Run training &amp; evaluation first.</p>
            </div>
          ) : (
            <>
              {/* Dataset Audit & Leakage Card */}
              <div className="card" style={{ marginBottom: 20 }}>
                <h2>1. Dataset Audit &amp; Cross-Split Leakage Verification</h2>
                <p style={{ fontSize: '0.86rem', color: 'var(--text-muted)', marginTop: 0 }}>
                  {experiments.audit_summary.split_terminology_note} ·{' '}
                  <strong>Positive Class:</strong> {experiments.positive_class_convention}
                </p>
                <div className="metrics-grid">
                  <div className="metric-box">
                    <div className="k">Raw Pairs</div>
                    <div className="v">{experiments.audit_summary.dataset_audit.initial_rows}</div>
                  </div>
                  <div className="metric-box">
                    <div className="k">Retained Pairs</div>
                    <div className="v">{experiments.audit_summary.dataset_audit.retained_rows}</div>
                  </div>
                  <div className="metric-box">
                    <div className="k">Unique Captions / Images</div>
                    <div className="v">
                      {experiments.audit_summary.dataset_audit.uniqueness.unique_caption_hashes} /{' '}
                      {experiments.audit_summary.dataset_audit.uniqueness.unique_image_md5}
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="k">Protocol A Overlap</div>
                    <div className="v">
                      <span className={`badge ${experiments.audit_summary.protocol_a_leakage_audit.leakage_detected ? 'badge-warn' : 'badge-ok'}`}>
                        {experiments.audit_summary.protocol_a_leakage_audit.leakage_detected
                          ? `${experiments.audit_summary.protocol_a_leakage_audit.overlap_by_identity.caption_id?.unique_leaked_identities ?? 0} leaked IDs`
                          : '0 Overlap'}
                      </span>
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="k">Protocol B Overlap</div>
                    <div className="v">
                      <span className={`badge ${experiments.audit_summary.protocol_b_leakage_audit.leakage_detected ? 'badge-bad' : 'badge-ok'}`}>
                        {experiments.audit_summary.protocol_b_leakage_audit.leakage_detected ? 'Leakage Found' : '0 Overlap Verified'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Model Comparison Table */}
              <div className="card" style={{ marginBottom: 20 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
                  <h2 style={{ margin: 0 }}>2. Baselines, Shortcut Controls &amp; Ablation Results (Multi-Seed Mean ± Std)</h2>
                  <div className="btn-row" style={{ marginTop: 0 }}>
                    <button
                      className={`chip ${selectedProto === 'protocol_b' ? 'active' : ''}`}
                      style={selectedProto === 'protocol_b' ? { background: '#0f172a', color: '#fff' } : {}}
                      onClick={() => setSelectedProto('protocol_b')}
                    >
                      Protocol B (Group-Disjoint)
                    </button>
                    <button
                      className={`chip ${selectedProto === 'protocol_a' ? 'active' : ''}`}
                      style={selectedProto === 'protocol_a' ? { background: '#0f172a', color: '#fff' } : {}}
                      onClick={() => setSelectedProto('protocol_a')}
                    >
                      Protocol A (Standard Split)
                    </button>
                  </div>
                </div>

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Configuration</th>
                        <th>Role</th>
                        <th>Accuracy</th>
                        <th>Macro F1</th>
                        <th>Pos Prec</th>
                        <th>Pos Rec</th>
                        <th>Pos F1</th>
                        <th>ROC-AUC</th>
                        <th>PR-AUC</th>
                        <th>Brier</th>
                        <th>ECE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeRows.map((row) => (
                        <tr key={row.model_id}>
                          <td>
                            <strong>{row.name}</strong>
                            <div className="mono" style={{ fontSize: '0.73rem', color: '#64748b' }}>
                              {row.model_id} (n={row.n_seeds})
                            </div>
                          </td>
                          <td>
                            <span className={`badge ${row.legitimate_pair_judgement ? 'badge-ok' : 'badge-warn'}`}>
                              {row.legitimate_pair_judgement ? 'Pair Model' : 'Shortcut Control'}
                            </span>
                          </td>
                          <td className="mono">{fmtStat(row.accuracy)}</td>
                          <td className="mono"><strong>{fmtStat(row.macro_f1)}</strong></td>
                          <td className="mono">{fmtStat(row.pos_precision)}</td>
                          <td className="mono">{fmtStat(row.pos_recall)}</td>
                          <td className="mono">{fmtStat(row.pos_f1)}</td>
                          <td className="mono">{fmtStat(row.roc_auc)}</td>
                          <td className="mono">{fmtStat(row.pr_auc)}</td>
                          <td className="mono">{row.brier_score ? row.brier_score.mean.toFixed(4) : '—'}</td>
                          <td className="mono">{row.ece ? row.ece.mean.toFixed(4) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Figures: Comparison, Confusion Matrix, Calibration */}
              <div className="grid-2" style={{ marginBottom: 20 }}>
                <div className="card">
                  <h3>Confusion Matrix ({selectedProto.toUpperCase()})</h3>
                  <img
                    src={`${figures}/confusion_matrix_${selectedProto}.png`}
                    alt="Confusion Matrix"
                    className="fig-img"
                  />
                </div>
                <div className="card">
                  <h3>Calibration Reliability ({selectedProto.toUpperCase()})</h3>
                  <img
                    src={`${figures}/reliability_${selectedProto}.png`}
                    alt="Reliability Diagram"
                    className="fig-img"
                  />
                  {experiments.calibration_comparison[selectedProto] && (
                    <div className="notice-box" style={{ marginTop: 10 }}>
                      Temp T = <strong>{experiments.calibration_comparison[selectedProto].temperature}</strong> ·
                      Val NLL: {experiments.calibration_comparison[selectedProto].val_nll_before} →{' '}
                      {experiments.calibration_comparison[selectedProto].val_nll_after} ·
                      Test ECE: {experiments.calibration_comparison[selectedProto].test_uncalibrated.ece} →{' '}
                      <strong>{experiments.calibration_comparison[selectedProto].test_calibrated.ece}</strong>
                    </div>
                  )}
                </div>
              </div>

              <div className="card" style={{ marginBottom: 20 }}>
                <h3>Protocol A vs Protocol B Macro-F1 Comparison</h3>
                <img
                  src={`${figures}/protocol_a_vs_b_comparison.png`}
                  alt="Protocol A vs B"
                  className="fig-img"
                />
              </div>

              {/* Error Analysis */}
              <div className="card">
                <h2>3. Protocol B Test Error Analysis (TC-06 &amp; TC-07 Samples)</h2>
                <p style={{ fontSize: '0.86rem', color: 'var(--text-muted)', marginTop: 0 }}>
                  Total test samples: <strong>{experiments.error_analysis_overview.total_test_samples}</strong> ·
                  Errors: <strong>{experiments.error_analysis_overview.total_errors}</strong> (
                  {experiments.error_analysis_overview.false_positive_count} False Positives /{' '}
                  {experiments.error_analysis_overview.false_negative_count} False Negatives)
                </p>
                <div className="preset-chips">
                  {Object.entries(experiments.error_analysis_overview.error_tag_frequencies).map(([tag, cnt]) => (
                    <span key={tag} className="chip">
                      {tag}: <strong>{cnt}</strong>
                    </span>
                  ))}
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Pair ID</th>
                        <th>Type</th>
                        <th>P(Mismatch)</th>
                        <th>Cosine</th>
                        <th>Tags</th>
                        <th>Caption Excerpt</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        ...experiments.error_analysis_overview.sample_false_negatives,
                        ...experiments.error_analysis_overview.sample_false_positives,
                      ].map((e) => (
                        <tr key={e.pair_id}>
                          <td className="mono">{e.pair_id}</td>
                          <td>
                            <span className={`badge ${e.true_label === 1 ? 'badge-bad' : 'badge-warn'}`}>
                              {e.true_label === 1 ? 'FN (TC-06)' : 'FP (TC-07)'}
                            </span>
                          </td>
                          <td className="mono">{(e.calibrated_mismatch_prob * 100).toFixed(1)}%</td>
                          <td className="mono">{e.clip_cosine_similarity.toFixed(3)}</td>
                          <td className="mono" style={{ fontSize: '0.75rem' }}>{e.tags.join(', ')}</td>
                          <td style={{ maxWidth: 420, whiteSpace: 'normal' }}>{e.caption}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {activeTab === 'verification' && (
        <div className="card">
          <h2>System Readiness &amp; Report Verification Matrix (Table 5.2)</h2>
          <div className="metrics-grid" style={{ marginBottom: 16 }}>
            <div className="metric-box">
              <div className="k">CLIP Backbone</div>
              <div className="v" style={{ fontSize: '0.92rem' }}>{health?.clip_model_name ?? '—'}</div>
            </div>
            <div className="metric-box">
              <div className="k">Trained Protocol</div>
              <div className="v" style={{ fontSize: '0.92rem' }}>{health?.trained_protocol ?? '—'}</div>
            </div>
            <div className="metric-box">
              <div className="k">Device</div>
              <div className="v" style={{ fontSize: '0.92rem' }}>{health?.device_name ?? '—'}</div>
            </div>
            <div className="metric-box">
              <div className="k">Checkpoint SHA-256</div>
              <div className="v" style={{ fontSize: '0.82rem' }}>
                {health?.checkpoint_sha256 ? `${health.checkpoint_sha256.slice(0, 14)}…` : '—'}
              </div>
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Case</th>
                  <th>Scenario</th>
                  <th>Implemented Safeguard &amp; Behaviour</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="mono">TC-01</td>
                  <td>Valid caption + valid image</td>
                  <td>Returns pair label, calibrated mismatch probability, raw logit, cosine score, model ID &amp; SHA-256 hash</td>
                </tr>
                <tr>
                  <td className="mono">TC-02</td>
                  <td>Caption present; image missing</td>
                  <td>Explicitly abstains with <span className="mono">insufficient_paired_input</span> status</td>
                </tr>
                <tr>
                  <td className="mono">TC-03</td>
                  <td>Image present; caption missing</td>
                  <td>Explicitly abstains with <span className="mono">insufficient_paired_input</span> status</td>
                </tr>
                <tr>
                  <td className="mono">TC-04</td>
                  <td>Non-image or corrupt upload</td>
                  <td>Rejects via PIL decode/verify &amp; size bounds with HTTP 400 validation error</td>
                </tr>
                <tr>
                  <td className="mono">TC-05</td>
                  <td>Repeated caption/image identities across splits</td>
                  <td>Detected by <span className="mono">audit_cross_split_leakage()</span>; eliminated in Protocol B (0 overlap)</td>
                </tr>
                <tr>
                  <td className="mono">TC-06</td>
                  <td>High match score on hard mismatched pair</td>
                  <td>Logged &amp; tagged in <span className="mono">results/error_analysis.json</span> for failure review</td>
                </tr>
                <tr>
                  <td className="mono">TC-07</td>
                  <td>Low match score on valid generic pair</td>
                  <td>Logged &amp; tagged in <span className="mono">results/error_analysis.json</span> for failure review</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
