import { useEffect, useState } from 'react'
import MetricChart from './MetricChart'
import { percent, readJSON } from './api'

export default function ModelEvaluation({ catalog, modelId, onModelChange, onInspect }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('incorrect')
  const [classFilter, setClassFilter] = useState('all')
  const [page, setPage] = useState(0)
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    fetch(`/api/classifier/results/${modelId}`, { signal: controller.signal })
      .then(readJSON).then((result) => { setData(result); setError('') })
      .catch((err) => { if (!controller.signal.aborted) setError(err instanceof TypeError ? 'Cannot reach the API. Check the backend on port 8000.' : err.message) })
    return () => controller.abort()
  }, [modelId, retry])

  const current = data?.id === modelId ? data : null
  const examples = current?.examples.filter((item) =>
    (filter === 'all' || item.correct === (filter === 'correct')) &&
    (classFilter === 'all' || item.actual === classFilter)) || []
  const totalPages = Math.max(1, Math.ceil(examples.length / 6))
  const visiblePage = Math.min(page, totalPages - 1)

  return <section className="results-panel final-panel" aria-labelledby="evaluation-title">
    <h2 id="evaluation-title">Model evaluation</h2>
    <p className="results-intro">{catalog.split_counts.train} train / {catalog.split_counts.val} validation / {catalog.split_counts.test} test images. Models trained from scratch on the same data.</p>
    <div className="results-table-wrap">
      <table className="results-table">
        <caption>Test comparison · 150 images</caption>
        <thead><tr><th scope="col">Model</th><th scope="col">Selection</th><th scope="col">Epoch</th><th scope="col">Accuracy</th><th scope="col">Macro F1</th><th scope="col">Loss</th></tr></thead>
        <tbody>{catalog.models.map((model) => <tr key={model.id} className={model.id === modelId ? 'active-result' : ''}>
          <th scope="row"><button type="button" className="table-model-button" onClick={() => { onModelChange(model.id); setPage(0) }}>{model.name}</button></th>
          <td>{model.selection === 'loss' ? 'Lowest loss' : 'Highest accuracy'}</td><td>{model.epoch}</td>
          <td>{percent(model.test_accuracy)}</td><td>{model.macro_f1.toFixed(3)}</td><td>{model.test_loss.toFixed(4)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p className="hint">Accuracy ties use lower validation loss. HW2 MLP and HW3 fixed-fusion architectures retrained with the same AdamW settings as ConvNeXt. </p>
    {error && <p className="error-message" role="alert">{error} <button className="secondary-button" onClick={() => setRetry((value) => value + 1)}>Retry</button></p>}
    {!current && !error && <p role="status">Loading model details…</p>}
    {current && <>
      <h3>{current.name} · {current.selection === 'loss' ? 'lowest validation loss' : 'highest validation accuracy'}</h3>
      <div className="model-facts">
        <div><span>Architecture</span><strong>{current.architecture}</strong></div>
        <div><span>Selected epoch / parameters</span><strong>{current.epoch} / {current.config.parameters.toLocaleString()}</strong></div>
      </div>
      <p className="hint">{current.config.epochs} epochs · {current.config.optimizer} · learning rate {current.config.learning_rate} · weight decay {current.config.weight_decay} · batch {current.config.batch_size} · seed {current.config.seed}</p>
      <details className="experiment-details" open>
        <summary>Training curves</summary>
        <div className="chart-legend"><span className="legend-train">Training</span><span className="legend-val">Validation</span></div>
        <MetricChart history={current.history} epochs={current.config.epochs} metric="loss" title="Loss vs Epoch" selectedEpoch={current.epoch} />
        <MetricChart history={current.history} epochs={current.config.epochs} metric="accuracy" title="Accuracy vs Epoch" selectedEpoch={current.epoch} />
      </details>
      <div className="results-table-wrap">
        <table className="results-table confusion-table">
          <caption>Confusion matrix</caption>
          <thead><tr><th scope="col">Actual ↓ / Predicted →</th>{current.classes.map((name) => <th scope="col" key={name}>{name}</th>)}</tr></thead>
          <tbody>{current.confusion_matrix.map((row, index) => <tr key={current.classes[index]}>
            <th scope="row">{current.classes[index]}</th>{row.map((count, col) => <td key={current.classes[col]} style={{ backgroundColor: `rgba(${index === col ? '53,104,89' : '226,143,69'},${count / 65})` }}>{count}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
      <div className="results-table-wrap">
        <table className="results-table">
          <caption>Per-class test performance</caption>
          <thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></tr></thead>
          <tbody>{Object.entries(current.per_class).map(([name, row]) => <tr key={name}><th scope="row">{name}</th><td>{percent(row.precision)}</td><td>{percent(row.recall)}</td><td>{row.f1.toFixed(3)}</td></tr>)}</tbody>
        </table>
      </div>
      <p className="hint">Precision: how often a predicted label is right. Recall: how many images of that class were found. </p>
      <h3>Inspect test predictions</h3>
      <div className="prediction-inputs example-filters">
        <label>Outcome<select value={filter} onChange={(event) => { setFilter(event.target.value); setPage(0) }}><option value="incorrect">Incorrect</option><option value="correct">Correct</option><option value="all">All</option></select></label>
        <label>Actual class<select value={classFilter} onChange={(event) => { setClassFilter(event.target.value); setPage(0) }}><option value="all">All classes</option>{current.classes.map((name) => <option key={name}>{name}</option>)}</select></label>
      </div>
      <p className="hint">{examples.length} matching images, in dataset order. Click an image to inspect it in the classifier.</p>
      <div className="example-grid">{examples.slice(visiblePage * 6, visiblePage * 6 + 6).map((item) => <button className="example-card" key={item.sample_id} type="button" onClick={() => onInspect(item.sample_id)}>
        <img src={`/api${item.url}`} alt={`Actual ${item.actual}, predicted ${item.predicted}`} loading="lazy" />
        <span>Actual: <strong>{item.actual}</strong></span><span>Predicted: {item.predicted}</span><span className={item.correct ? 'correct-label' : 'incorrect-label'}>{item.correct ? 'Correct' : 'Incorrect'} · {percent(item.confidence)}</span>
      </button>)}</div>
      {examples.length === 0 && <p>No images match these filters.</p>}
      <div className="example-pagination"><button className="secondary-button" disabled={visiblePage === 0} onClick={() => setPage(visiblePage - 1)}>Previous</button><span>Page {visiblePage + 1} / {totalPages}</span><button className="secondary-button" disabled={visiblePage >= totalPages - 1} onClick={() => setPage(visiblePage + 1)}>Next</button></div>
    </>}
  </section>
}
