import React from 'react';
import { useInferenceStore } from '../../store/inferenceStore';
import type { AnomalyStatus, DetectionBox } from '../../types';
import { Activity } from 'lucide-react';

interface StatusBarProps {
  anomalyStatus?: AnomalyStatus;
  fps?: number;
  backendStatus?: string;
  detections?: DetectionBox[];
}

export const StatusBar: React.FC<StatusBarProps> = ({
  fps = 0,
}) => {
  const stats = useInferenceStore((state) => state.stats);

  const displayFps = fps > 0 ? fps : (stats.fps || 0);
  const mlSeq = Array.isArray(stats.sequence) ? stats.sequence : [];
  const steps = stats.steps || [];
  const totalSteps = stats.steps_total ?? steps.length;
  const doneCount = stats.steps_done ?? (Array.isArray(stats.order_done) ? stats.order_done.length : 0);
  const progressPercent = totalSteps > 0 ? Math.min(100, Math.round((doneCount / totalSteps) * 100)) : 0;

  const mlStatus = String(stats.verdict || stats.ml_status || stats.status || '');
  const isAnomaly = mlStatus === 'OUT OF ORDER' || mlStatus === 'ANOMALY' || stats.verdict === 'ANOMALY';
  const isWarning = mlStatus === 'UNCERTAIN' || mlStatus === 'STEP IN PROGRESS';
  const activeSeqItem = mlSeq.find(
    (s): s is Exclude<typeof s, number> =>
      typeof s === 'object' && s !== null && (s.kind === 'doing' || s.kind === 'taken' || s.kind === 'confirming' || s.kind === 'warning')
  );
  const activeStepObj = steps.find(
    (s) => s.kind === 'doing' || s.kind === 'taken' || s.kind === 'confirming' || s.kind === 'warning' || s.status === 'doing' || s.status === 'confirming'
  );
  const inProgStep = Array.isArray(stats.in_progress) && stats.in_progress.length > 0 ? Number(stats.in_progress[0]) : null;
  const doing = activeSeqItem ? Number(activeSeqItem.step) : activeStepObj ? Number(activeStepObj.step ?? activeStepObj.id) : inProgStep;
  const doingLabel = activeSeqItem?.label || activeStepObj?.label || (mlStatus && mlStatus !== 'idle' && mlStatus !== 'IDLE' ? mlStatus : '—');
  const frameCount = typeof stats.frame === 'number' ? stats.frame : 0;
  const latencyMs = Math.round(Number(stats.latency_ms?.total ?? 0));

  return (
    <div className="absolute bottom-3 left-1/2 transform -translate-x-1/2 z-30 pointer-events-auto animate-in fade-in slide-in-from-bottom-2 duration-300 max-w-[calc(100%-24px)] w-auto">
      <div className="flex items-center gap-3 sm:gap-5 px-3.5 sm:px-5 py-2 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border border-[var(--border-color)] shadow-xl text-[var(--text-primary)]">

        {/* Currently Doing Step */}
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded-lg bg-[var(--accent-soft)] border border-[var(--accent-main)]/30 flex items-center justify-center text-[var(--accent-main)] font-mono font-bold text-xs shrink-0">
            {doing ? `#${doing}` : '—'}
          </div>
          <div className="flex flex-col">
            <span className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider font-bold">
              Doing
            </span>
            <span className="text-xs sm:text-sm font-bold text-[var(--text-primary)] truncate max-w-[140px] sm:max-w-[200px]">
              {doingLabel}
            </span>
          </div>
        </div>

        <div className="h-6 w-[1px] bg-[var(--border-color)]" />

        {/* Steps Progress */}
        <div className="flex flex-col items-center">
          <span className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider font-bold">
            Progress
          </span>
          <div className="flex items-center gap-1 mt-0.5 font-mono">
            <span className="text-xs sm:text-sm font-extrabold text-[var(--accent-main)]">
              {doneCount}
            </span>
            <span className="text-xs text-[var(--text-muted)]">/</span>
            <span className="text-xs sm:text-sm font-extrabold text-emerald-600 dark:text-emerald-400">
              {totalSteps}
            </span>
            <span className="text-[10px] font-bold text-[var(--accent-main)] ml-1">
              ({progressPercent}%)
            </span>
          </div>
        </div>

        <div className="h-6 w-[1px] bg-[var(--border-color)]" />

        {/* Status Badge */}
        <div className="flex items-center gap-1.5">
          <span
            className={`px-2.5 py-1 rounded-lg text-xs font-black tracking-wide uppercase border ${
              isAnomaly
                ? 'bg-[var(--status-bad-bg)] text-[var(--status-bad-text)] border-[var(--status-bad)]'
                : isWarning
                ? 'bg-[var(--status-warn-bg)] text-[var(--status-warn-text)] border-[var(--status-warn)]'
                : 'bg-[var(--status-ok-bg)] text-[var(--status-ok-text)] border-[var(--status-ok)]'
            }`}
          >
            {mlStatus || 'IDLE'}
          </span>
        </div>

        {/* Telemetry Metrics */}
        <div className="h-6 w-[1px] bg-[var(--border-color)]" />
        <div className="flex items-center gap-3 text-xs font-mono">
          <div className="flex items-center gap-1 text-[var(--text-secondary)]">
            <Activity className="w-3.5 h-3.5 text-[var(--accent-main)]" />
            <span className="font-bold text-[var(--accent-main)]">{displayFps > 0 ? displayFps.toFixed(1) : '0.0'}</span>
            <span className="text-[10px] text-[var(--text-muted)]">FPS</span>
          </div>

          <div className="flex items-center gap-1 text-[var(--text-secondary)]">
            <span className="font-bold">{latencyMs}</span>
            <span className="text-[10px] text-[var(--text-muted)]">ms</span>
          </div>

          <div className="hidden sm:flex items-center gap-1 text-[var(--text-secondary)]">
            <span className="font-bold">#{frameCount}</span>
            <span className="text-[10px] text-[var(--text-muted)]">frames</span>
          </div>
        </div>

      </div>
    </div>
  );
};
