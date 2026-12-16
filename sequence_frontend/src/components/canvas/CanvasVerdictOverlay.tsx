import React from 'react';
import { AlertCircle, AlertTriangle, ArrowRight, CheckCircle2, Info, X } from 'lucide-react';
import type { CanvasVerdictData } from '../../store/inferenceStore';

interface CanvasVerdictOverlayProps {
  data: CanvasVerdictData;
  onClose: () => void;
}

export const CanvasVerdictOverlay: React.FC<CanvasVerdictOverlayProps> = ({ data, onClose }) => {
  const verdictUpper = String(data.verdict || '').toUpperCase();
  const isNormal = verdictUpper === 'NORMAL';
  const isAnomaly = verdictUpper === 'ANOMALY';

  const borderClass = isNormal
    ? 'border-emerald-500/80'
    : isAnomaly
      ? 'border-rose-500/80'
      : 'border-amber-500/80';

  const topBarClass = isNormal
    ? 'bg-emerald-500'
    : isAnomaly
      ? 'bg-rose-500'
      : 'bg-amber-500';

  const titleColorClass = isNormal
    ? 'text-emerald-600 dark:text-emerald-400'
    : isAnomaly
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-amber-600 dark:text-amber-400';

  const stepStatusMap = new Map<number, string>(
    data.steps.map((s) => [Number(s.step), String(s.status || '').toUpperCase()])
  );

  return (
    <div className="absolute inset-0 z-30 flex items-center justify-center p-3 sm:p-6 bg-slate-950/35 backdrop-blur-[1.5px] pointer-events-auto animate-in fade-in duration-200">
      <div
        className={`relative w-full max-w-xl overflow-hidden rounded-2xl bg-[var(--bg-card)]/95 border-2 shadow-2xl backdrop-blur-md text-[var(--text-primary)] ${borderClass}`}
      >
        {/* Top Accent Strip matching Verdict Theme */}
        <div className={`h-1 w-full ${topBarClass}`} />

        <div className="p-4 sm:p-5">
          {/* Card Header Row */}
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2 min-w-0 flex-wrap">
              <span className="px-2.5 py-0.5 rounded-full bg-[var(--bg-card-subtle)] border border-[var(--border-color)] text-xs font-mono font-bold text-[var(--text-primary)]">
                {data.sequence_name}
              </span>
              {data.output_dir ? (
                <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-[11px] font-bold text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="w-3 h-3" />
                  Saved
                </span>
              ) : (
                <span className="px-2 py-0.5 rounded-full bg-[var(--bg-card-subtle)] border border-[var(--border-color)] text-[11px] font-medium text-[var(--text-muted)]">
                  Unsaved
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close verdict card"
              title="Dismiss verdict card"
              className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-card-subtle)] transition-colors cursor-pointer shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Large Centered Verdict Title */}
          <div className="flex items-center justify-center gap-2.5 mb-2.5">
            {isNormal ? (
              <CheckCircle2 className={`w-7 h-7 shrink-0 ${titleColorClass}`} />
            ) : isAnomaly ? (
              <AlertCircle className={`w-7 h-7 shrink-0 ${titleColorClass}`} />
            ) : (
              <Info className={`w-7 h-7 shrink-0 ${titleColorClass}`} />
            )}
            <h2 className={`text-xl sm:text-2xl font-black tracking-tight uppercase ${titleColorClass}`}>
              FINAL: {verdictUpper || 'COMPLETED'}
            </h2>
          </div>

          {/* Sequence Order Chips */}
          <div className="flex items-center justify-center gap-1.5 flex-wrap mb-3.5 text-xs">
            <span className="font-semibold text-[var(--text-secondary)] mr-1">Sequence:</span>
            {data.order_done.length > 0 ? (
              data.order_done.map((stepNum, idx) => {
                const st = stepStatusMap.get(Number(stepNum)) || '';
                const chipBad = st === 'MISSING' || st === 'OUT OF ORDER' || st === 'OUT_OF_ORDER';
                return (
                  <React.Fragment key={`${stepNum}-${idx}`}>
                    {idx > 0 && <ArrowRight className="w-3 h-3 text-[var(--text-muted)]" />}
                    <span
                      className={`w-6 h-6 rounded-md border flex items-center justify-center font-bold text-[11px] tabular-nums ${
                        chipBad
                          ? 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35'
                          : 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35'
                      }`}
                    >
                      {stepNum}
                    </span>
                  </React.Fragment>
                );
              })
            ) : (
              <span className="text-[var(--text-muted)] italic">none</span>
            )}
          </div>

          {/* Full Step-by-Step Verification Table */}
          {data.steps.length > 0 && (
            <div className="rounded-xl border border-[var(--border-color)] overflow-hidden bg-[var(--bg-card-subtle)]/40 mb-3">
              <div className="max-h-[210px] overflow-y-auto divide-y divide-[var(--border-color)]">
                {data.steps.map((s) => {
                  const stUpper = String(s.status || '').toUpperCase();
                  const isOk = stUpper === 'OK' || stUpper === 'DONE';
                  const isBad = stUpper === 'MISSING' || stUpper === 'OUT OF ORDER' || stUpper === 'OUT_OF_ORDER';
                  const timeLabel = s.done_s != null && Number.isFinite(Number(s.done_s))
                    ? `${Number(s.done_s).toFixed(1)}s`
                    : '—';
                  return (
                    <div
                      key={s.step}
                      className={`flex items-center justify-between gap-3 px-3 py-2 text-xs ${
                        isBad ? 'bg-rose-500/10' : ''
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <span className="font-mono font-bold text-[var(--text-muted)] shrink-0">
                          {s.step}.
                        </span>
                        <span className="font-medium text-[var(--text-primary)] truncate" title={s.label}>
                          {s.label}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 shrink-0">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-extrabold uppercase tracking-wider border ${
                            isOk
                              ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                              : isBad
                                ? 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35'
                                : 'bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/30'
                          }`}
                        >
                          {stUpper || 'PENDING'}
                        </span>
                        <span className="font-mono text-[11px] font-semibold text-[var(--text-secondary)] w-11 text-right tabular-nums">
                          {timeLabel}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Full Anomaly Reasons Callout */}
          {data.anomalies && data.anomalies.length > 0 && (
            <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 px-3 py-2.5 text-xs text-rose-700 dark:text-rose-300 space-y-1 max-h-[96px] overflow-y-auto">
              {data.anomalies.map((msg, i) => (
                <div key={i} className="flex items-start gap-2 leading-snug font-medium">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>{msg}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
