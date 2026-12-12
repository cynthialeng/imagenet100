import { useEffect, useRef, useState } from 'react'
import ModelEvaluation from './ModelEvaluation'
import { percent, readJSON } from './api'

export default function ClassifierWorkspace({ view, onViewChange }) {
  const [catalog, setCatalog] = useState(null)
  const [samples, setSamples] = useState([])
  const [modelId, setModelId] = useState('convnext_loss')
  const [sampleId, setSampleId] = useState('')
  const [classFilter, setClassFilter] = useState('all')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [compare, setCompare] = useState(true)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loadError, setLoadError] = useState('')
  const [busy, setBusy] = useState(false)
  const [retry, setRetry] = useState(0)
  const request = useRef(null)
  const fileInput = useRef(null)
  const sample = samples.find((item) => String(item.id) === sampleId)
  const selectedModel = catalog?.models.find((item) => item.id === modelId)

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([
      fetch('/api/classifier/models', { signal: controller.signal }).then(readJSON),
      fetch('/api/prediction-samples', { signal: controller.signal }).then(readJSON),
    ]).then(([models, images]) => { setCatalog(models); setSamples(images); setLoadError('') })
      .catch((err) => { if (!controller.signal.aborted) setLoadError(err instanceof TypeError ? 'Cannot reach the API. Start the backend on port 8000, then retry.' : err.message) })
    return () => controller.abort()
  }, [retry])
  useEffect(() => () => { request.current?.abort() }, [])
  useEffect(() => preview ? () => URL.revokeObjectURL(preview) : undefined, [preview])

  function resetResult() {
    request.current?.abort()
    request.current = null
    setBusy(false)
    setResult(null)
    setError('')
  }
  function changeModel(id) { resetResult(); setModelId(id) }
  function selectSample(id) {
    resetResult()
    setSampleId(String(id))
    setFile(null)
    setPreview('')
    if (fileInput.current) fileInput.current.value = ''
  }
  function upload(event) {
    resetResult()
    setSampleId('')
    setFile(null)
    setPreview('')
    const next = event.target.files[0]
    if (!next) return
    if (!next.size || next.size > 10 * 1024 * 1024) {
      setError('Choose a nonempty image of 10 MB or smaller.')
      event.target.value = ''
      return
    }
    setFile(next)
    setPreview(URL.createObjectURL(next))
  }
  async function predict() {
    const controller = new AbortController()
    request.current?.abort()
    request.current = controller
    setBusy(true); setError(''); setResult(null)
    try {
      let input = file
      if (!input && sample) {
        const response = await fetch(`/api${sample.url}`, { signal: controller.signal })
        if (!response.ok) throw new Error('Could not load this sample image.')
        input = await response.blob()
      }
      const data = await fetch(`/api/classifier/predict?model_id=${encodeURIComponent(modelId)}&compare=${compare}`, {
        method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: input, signal: controller.signal,
      }).then(readJSON)
      if (request.current === controller) setResult(data)
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof TypeError ? 'Cannot reach the API. Check the backend on port 8000, then retry.' : err.message)
    } finally {
      if (request.current === controller) setBusy(false)
    }
  }

  if (loadError) return <p className="error-message" role="alert">{loadError} <button className="secondary-button" onClick={() => setRetry((value) => value + 1)}>Retry</button></p>
  if (!catalog) return <p className="loading" role="status">Loading classifier…</p>
  return <>
    <div hidden={view !== 'predict'}>
      <section className="prediction-panel final-panel" aria-labelledby="classifier-heading">
        <h2 id="classifier-heading">Classify an image</h2>
        <p className="prediction-intro">Choose a tabby cat, cauliflower, or computer keyboard.</p>
        <div className="prediction-inputs">
          <label>Model and checkpoint
            <select value={modelId} onChange={(event) => changeModel(event.target.value)}>{catalog.models.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.selection === 'loss' ? 'lowest loss' : 'highest accuracy'} · epoch {item.epoch}</option>)}</select>
          </label>
        </div>
        <p className="hint">{selectedModel?.parameters.toLocaleString()} parameters.</p>
        <div className="prediction-inputs example-filters">
          <label>Class<select value={classFilter} onChange={(event) => { selectSample(''); setClassFilter(event.target.value) }}><option value="all">All classes</option>{catalog.classes.map((name) => <option key={name}>{name}</option>)}</select></label>
          <label>Test sample<select value={sampleId} onChange={(event) => selectSample(event.target.value)}>
            <option value="">Choose an image…</option>{samples.filter((item) => classFilter === 'all' || item.ground_truth_label === classFilter).map((item) => <option key={item.id} value={String(item.id)}>{item.ground_truth_label} — {item.filename}</option>)}
          </select></label>
        </div>
        <div className="prediction-inputs"><label>Or upload your image<input ref={fileInput} type="file" accept="image/*" onChange={upload} /></label></div>
        {(sample || file) && <div className="prediction-preview">
          <a href={file ? preview : `/api${sample.url}`} target="_blank" rel="noreferrer" title="Open full-size image"><img src={file ? preview : `/api${sample.url}`} alt={sample ? sample.ground_truth_label : 'Uploaded image'} onError={() => setError('The browser could not preview this image. Try a JPEG or PNG.')} /></a>
          <p>{file ? file.name : `Actual: ${sample.ground_truth_label}`}</p>
        </div>}
        <label className="compare-checkbox"><input type="checkbox" checked={compare} onChange={(event) => { resetResult(); setCompare(event.target.checked) }} /> Compare with MLP and fixed fusion</label>
        <button className="predict-button" type="button" disabled={busy || (!sample && !file)} onClick={predict}>{busy ? 'Predicting…' : 'Predict image'}</button>
        <div role="status" aria-live="polite" aria-busy={busy}>
          {error && <p className="error-message" role="alert">{error}</p>}
          {result && <div className="prediction-comparison">{result.predictions.map((item) => <article className="prediction-result" key={item.model_id}>
            <p className="result-model-name">{item.name}{item.model_id === modelId ? ' · selected' : ''}</p>
            <h3>{item.predicted_class}</h3>
            <p>{sample ? (sample.ground_truth_label === item.predicted_class ? 'Matches actual label' : `Incorrect · actual: ${sample.ground_truth_label}`) : 'Actual label unknown for uploads'} · {item.inference_ms.toFixed(1)} ms</p>
            {item.probabilities.map((entry) => <div className="probability-row" key={entry.class_name}><div><span>{entry.class_name}</span><strong>{percent(entry.probability)}</strong></div><progress value={entry.probability} max="1" aria-label={`${item.name}: ${entry.class_name} probability`} /></div>)}
          </article>)}</div>}
        </div>
        <p className="hint">Only these three classes are supported. </p>
        <button type="button" className="text-button" onClick={() => onViewChange('results')}>Inspect results and failure cases →</button>
      </section>
    </div>
    <div hidden={view !== 'results'}><ModelEvaluation catalog={catalog} modelId={modelId} onModelChange={changeModel} onInspect={(id) => { setClassFilter('all'); selectSample(id); onViewChange('predict') }} /></div>
  </>
}
