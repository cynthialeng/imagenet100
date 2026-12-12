const percent = (value) => `${(value * 100).toFixed(1)}%`

export default function MetricChart({ history, epochs, metric, title, selectedEpoch }) {
  const accuracy = metric === 'accuracy'
  const maximum = accuracy ? 1 : Math.max(0.1, ...history.flatMap((row) => [row.train_loss, row.val_loss])) * 1.1
  const x = (epoch) => 55 + ((epoch - 1) / Math.max(1, epochs - 1)) * 505
  const y = (value) => 175 - (value / maximum) * 150
  const tick = (value) => accuracy ? percent(value) : value.toFixed(2)

  return <figure className="live-chart">
    <figcaption>{title}{selectedEpoch ? ` · selected epoch ${selectedEpoch}` : ''}</figcaption>
    <svg viewBox="0 0 590 215" role="img" aria-label={`${title}: training and validation over ${history.length} completed epochs`}>
      {[0, maximum / 2, maximum].map((value) => <g key={value}>
        <line x1="55" x2="560" y1={y(value)} y2={y(value)} className="chart-grid" />
        <text x="47" y={y(value) + 4} textAnchor="end">{tick(value)}</text>
      </g>)}
      {[1, epochs].filter((value, index, array) => array.indexOf(value) === index).map((value) =>
        <text key={value} x={x(value)} y="194" textAnchor="middle">{value}</text>)}
      <text x="307" y="210" textAnchor="middle">Epoch</text>
      {selectedEpoch && <line className="chart-selected" x1={x(selectedEpoch)} x2={x(selectedEpoch)} y1="25" y2="175" />}
      {['train', 'val'].map((split) => <g key={split} className={`chart-${split}`}>
        <polyline fill="none" strokeWidth="2" points={history.map((row) => `${x(row.epoch)},${y(row[`${split}_${metric}`])}`).join(' ')} />
        {history.length > 0 && <circle cx={x(history.at(-1).epoch)} cy={y(history.at(-1)[`${split}_${metric}`])} r="3" />}
      </g>)}
    </svg>
  </figure>
}

