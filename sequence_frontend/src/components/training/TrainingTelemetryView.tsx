import React from 'react';
import {
  Clock,
  RotateCcw,
  Square,
  Plus,
  Hourglass,
  Cpu,
  Activity,
  TrendingDown,
} from 'lucide-react';
import type { TrainingJobState, TrainingStageInfo } from '../../types/trainingTypes';
import { TrainingCompletedView } from './TrainingCompletedView';
import { formatMlSeconds } from './TrainingStagesChecklist';

export const formatTrainingError = (raw?: string | null): string => {
  let msg = String(raw || '').trim();
  if (!msg) return 'Training failed. Check Live Terminal for details.';
  // Drop wrapper prefixes like `Something went wrong during "...": ` and Python exception names
  msg = msg.replace(/^Something went wrong during "[^"]+":\s*/i, '');
  msg = msg.replace(/^(?:RuntimeError|ValueError|OSError|FileNotFoundError|Exception):\s*/i, '');
  // Drop hardcoded ML example hint e.g. `(e.g. "black battery cover")`
  msg = msg.replace(/\s*\(e\.g\.\s*"[^"]*"\)/gi, '');
  // Keep first sentence / line concise for toast & single-line display
  msg = msg.split(/\r?\n/)[0].trim();
  return msg.length > 180 ? `${msg.slice(0, 177).trimEnd()}...` : msg;
};

interface TrainingTelemetryViewProps {
  job: TrainingJobState;
  fallbackModelName: string;
  isRunning: boolean;
  isStopping?: boolean;
  onStop: () => void;
  onReset: () => void;
  onNewTraining?: () => void;
  onDeploy: () => void;
}

const formatDurationClock = (totalSeconds?: number | null): string => {
  if (totalSeconds == null || !Number.isFinite(totalSeconds) || totalSeconds <= 0) return '00:00';
  const safe = Math.max(0, Math.round(totalSeconds));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  }
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
};

const formatEtaDisplay = (etaSeconds?: number | null): string => {
  if (etaSeconds == null || !Number.isFinite(etaSeconds) || etaSeconds <= 0) return '--';
  const safe = Math.round(etaSeconds);
  if (safe < 60) return `~${safe}s`;
  return `~${formatDurationClock(safe)}`;
};

export const TrainingTelemetryView: React.FC<TrainingTelemetryViewProps> = ({
  job,
  fallbackModelName,
  isRunning,
  isStopping = false,
  onStop,
  onReset,
  onNewTraining,
  onDeploy,
}) => {
  if (job.status === 'completed') {
    return (
      <TrainingCompletedView
        job={job}
        fallbackModelName={fallbackModelName}
        onStartInference={onDeploy}
        onNewTraining={onNewTraining || onReset}
      />
    );
  }

  const stages: TrainingStageInfo[] = job.stages && job.stages.length > 0 ? job.stages : [];
  const totalStages = stages.length || job.total_epochs || 0;
  const activeStageObj = stages.find((s) => s.status === 'active') || stages.find((s) => s.status === 'failed');
  const displayStageNum = activeStageObj
    ? activeStageObj.id + 1
    : totalStages > 0
      ? Math.min(totalStages, (job.current_epoch || 0) + 1)
      : (job.current_epoch || 0) + 1;

  const pct = Math.max(0, Math.min(100, Number(job.progress_percent) || 0));
  const ringSize = 200;
  const ringCenter = ringSize / 2;
  const ringRadius = 74;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringOffset = ringCircumference * (1 - pct / 100);
  const gradId = `train-ring-grad-${job.job_id || 'active'}`;
  const glowId = `train-ring-glow-${job.job_id || 'active'}`;
  const trackGlowId = `train-track-glow-${job.job_id || 'active'}`;

  const displayModelName = job.model_name || fallbackModelName || 'SOP Model';
  const isFailed = job.status === 'failed';
  const stageTitle = job.stage_name || activeStageObj?.title || 'Preparing Training';
  const rawDetail = job.stage_detail || activeStageObj?.description || 'Initializing ML training pipeline...';
  const stageDetail = isFailed ? formatTrainingError(job.error || rawDetail) : rawDetail;

  return (
    <div className="relative w-full flex-1 h-full min-h-[380px] lg:min-h-0 flex flex-col rounded-2xl bg-[var(--bg-card)] border border-[var(--border-color)] shadow-sm overflow-hidden select-none">
      {/* Compact Top Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 sm:px-5 py-3 bg-[var(--bg-card-subtle)] border-b border-[var(--border-color)] shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="text-xs sm:text-sm font-extrabold text-[var(--text-primary)] truncate">
            {displayModelName}
          </span>
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[10.5px] font-bold uppercase tracking-wider border shrink-0 ${isRunning
                ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                : isFailed
                  ? 'bg-[var(--status-bad-bg)] text-[var(--status-bad-text)] border-[var(--status-bad-border)]'
                  : 'bg-[var(--status-normal-bg)] text-[var(--status-normal-text)] border-[var(--status-normal-border)]'
              }`}
          >
            {isRunning && <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />}
            <span>{isRunning ? 'Training in Progress' : job.status}</span>
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0 whitespace-nowrap">
          {isRunning && (
            <button
              type="button"
              disabled={isStopping}
              onClick={onStop}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[var(--status-bad,#EF4444)] hover:opacity-90 text-white text-xs font-bold cursor-pointer transition-opacity disabled:opacity-60"
            >
              <Square className="w-3 h-3 fill-current" />
              <span>{isStopping ? 'Stopping...' : 'Stop Training'}</span>
            </button>
          )}
          {!isRunning && onNewTraining && (
            <button
              type="button"
              onClick={onNewTraining}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[var(--btn-primary-bg)] hover:bg-[var(--btn-primary-hover)] text-[var(--btn-primary-text)] text-xs font-bold shadow-xs cursor-pointer transition-colors"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Training</span>
            </button>
          )}
          {!isRunning && (
            <button
              type="button"
              onClick={onReset}
              className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer transition-colors"
            >
              <RotateCcw className="w-3 h-3" />
              <span>{isFailed ? 'Edit & Retry' : 'Back'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Centered Body */}
      <div className="flex-1 min-h-0 p-5 sm:p-8 overflow-y-auto custom-scrollbar flex flex-col items-center justify-center">
        <div className="w-full max-w-xl flex flex-col items-center text-center gap-5">
          {/* Top Icon & Headline */}
          <div className="flex flex-col items-center gap-1.5">
            <div className="w-11 h-11 rounded-2xl bg-amber-500/10 border border-amber-500/25 flex items-center justify-center text-amber-500 shadow-xs mb-1">
              <Cpu className={`w-5 h-5 ${isRunning ? 'animate-pulse' : ''}`} />
            </div>
            <h2 className="text-lg sm:text-xl font-extrabold text-[var(--text-primary)] tracking-tight">
              {isFailed ? 'Training Stopped with Error' : `Training ${displayModelName}`}
            </h2>
            {job.selected_video && (
              <p className="text-xs text-[var(--text-muted)] font-medium truncate max-w-sm">
                {job.selected_video}
                {job.model_kind ? ` · ${job.model_kind}` : ''}
              </p>
            )}
          </div>

          {/* Sleek Fluid Energy-Ring Progress Gauge */}
          <div className="relative flex items-center justify-center my-1" style={{ width: ringSize, height: ringSize }}>
            {/* Soft ambient radial halo */}
            <div
              className={`absolute inset-6 rounded-full blur-2xl transition-opacity duration-500 ${isFailed
                  ? 'bg-rose-500/20 opacity-90'
                  : isRunning
                    ? 'bg-[var(--accent-main)]/20 opacity-100 animate-pulse'
                    : 'bg-[var(--accent-main)]/10 opacity-70'
                }`}
            />

            <svg
              width={ringSize}
              height={ringSize}
              viewBox={`0 0 ${ringSize} ${ringSize}`}
              className="absolute inset-0 z-10 overflow-visible"
            >
              <defs>
                <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop
                    offset="0%"
                    stopColor={isFailed ? '#FB7185' : 'var(--accent-main, #7886C7)'}
                  />
                  <stop
                    offset="60%"
                    stopColor={isFailed ? '#F43F5E' : 'var(--accent-pond-dark, #5E6EB9)'}
                  />
                  <stop
                    offset="100%"
                    stopColor={isFailed ? '#DC2626' : 'var(--accent-main, #7886C7)'}
                  />
                </linearGradient>
                <filter id={glowId} x="-35%" y="-35%" width="170%" height="170%">
                  <feGaussianBlur stdDeviation="3.5" result="blur" />
                  <feMerge>
                    <feMergeNode in="blur" />
                    <feMergeNode in="SourceGraphic" />
                  </feMerge>
                </filter>
                <filter id={trackGlowId} x="-35%" y="-35%" width="170%" height="170%">
                  <feGaussianBlur stdDeviation="2.5" result="blur" />
                  <feMerge>
                    <feMergeNode in="blur" />
                    <feMergeNode in="SourceGraphic" />
                  </feMerge>
                </filter>
              </defs>

              {/* Enhanced Flowing Organic Outer Aura Waves */}
              {!isFailed && (
                <g filter={`url(#${trackGlowId})`}>
                  <ellipse
                    cx={ringCenter}
                    cy={ringCenter}
                    rx={ringRadius + 13}
                    ry={ringRadius + 5}
                    fill="none"
                    stroke="var(--accent-main)"
                    strokeWidth="1.6"
                    opacity={isRunning ? 0.34 : 0.16}
                    className={isRunning ? 'animate-spin' : ''}
                    style={{
                      transformOrigin: `${ringCenter}px ${ringCenter}px`,
                      animationDuration: '11s',
                    }}
                  />
                  <ellipse
                    cx={ringCenter}
                    cy={ringCenter}
                    rx={ringRadius + 6}
                    ry={ringRadius + 14}
                    fill="none"
                    stroke="var(--accent-pond-dark, var(--accent-main))"
                    strokeWidth="1.35"
                    opacity={isRunning ? 0.26 : 0.12}
                    className={isRunning ? 'animate-spin' : ''}
                    style={{
                      transformOrigin: `${ringCenter}px ${ringCenter}px`,
                      animationDuration: '15s',
                      animationDirection: 'reverse',
                    }}
                  />
                  <ellipse
                    cx={ringCenter}
                    cy={ringCenter}
                    rx={ringRadius + 16}
                    ry={ringRadius + 9}
                    fill="none"
                    stroke="var(--accent-main)"
                    strokeWidth="1.1"
                    opacity={isRunning ? 0.2 : 0.08}
                    className={isRunning ? 'animate-spin' : ''}
                    style={{
                      transformOrigin: `${ringCenter}px ${ringCenter}px`,
                      animationDuration: '20s',
                    }}
                  />
                </g>
              )}

              {/* Slimmer Glowing Track Ring */}
              <circle
                cx={ringCenter}
                cy={ringCenter}
                r={ringRadius}
                fill="none"
                stroke={isFailed ? '#F43F5E' : 'var(--accent-main)'}
                strokeWidth="8"
                opacity="0.14"
              />
              <circle
                cx={ringCenter}
                cy={ringCenter}
                r={ringRadius}
                fill="none"
                stroke={isFailed ? '#F43F5E' : 'var(--accent-main)'}
                strokeWidth="2"
                opacity="0.35"
                filter={`url(#${trackGlowId})`}
              />

              {/* Slimmer, Sleek Gradient Progress Arc */}
              <circle
                cx={ringCenter}
                cy={ringCenter}
                r={ringRadius}
                fill="none"
                stroke={`url(#${gradId})`}
                strokeWidth="8"
                strokeLinecap="round"
                strokeDasharray={ringCircumference}
                strokeDashoffset={ringOffset}
                transform={`rotate(-90 ${ringCenter} ${ringCenter})`}
                filter={pct > 0 ? `url(#${glowId})` : undefined}
                className="transition-all duration-500 ease-out"
              />
            </svg>

            {/* Clean Center Typography */}
            <div className="absolute inset-0 z-20 flex flex-col items-center justify-center pointer-events-none">
              <span className="text-4xl font-extrabold tracking-tight text-[var(--text-primary)] tabular-nums leading-none">
                {pct}%
              </span>
              <span className="mt-1.5 text-xs font-medium text-[var(--text-secondary)]">
                {isFailed ? 'Failed' : isRunning ? 'Training...' : 'Ready'}
              </span>
            </div>
          </div>

          {/* Active Stage Pill Card — full text visible without truncation */}
          <div className="w-full rounded-2xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] px-4 py-3.5 flex items-start gap-3.5 text-left shadow-xs">
            <div
              className={`w-10 h-10 rounded-full flex items-center justify-center shrink-0 border mt-0.5 ${isFailed
                  ? 'bg-[var(--status-bad-bg)] border-[var(--status-bad-border)] text-[var(--status-bad-text)]'
                  : 'bg-[var(--accent-pond-subtle)] border-[var(--accent-main)]/30 text-[var(--accent-main)]'
                }`}
            >
              <Activity className={`w-5 h-5 ${isRunning ? 'animate-pulse' : ''}`} />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs sm:text-sm font-extrabold text-[var(--text-primary)] leading-snug break-words">
                  <span className="text-[var(--accent-main)] mr-1.5">
                    Stage {displayStageNum}/{totalStages}
                  </span>
                  <span>· {stageTitle}</span>
                </p>
                {job.train_loss > 0 && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[var(--bg-card)] border border-[var(--border-color)] text-[10px] font-mono font-bold text-emerald-600 dark:text-emerald-400 shrink-0">
                    <TrendingDown className="w-3 h-3" />
                    {job.train_loss.toFixed(3)}
                  </span>
                )}
              </div>
              <p className="text-[11px] sm:text-xs text-[var(--text-secondary)] font-medium mt-1 leading-relaxed break-words">
                {stageDetail}
              </p>
            </div>
          </div>

          {/* Elapsed | ETA | Stage ETA | ML Estimate Footer */}
          <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-2 text-xs pt-1">
            <div className="flex items-center gap-1.5">
              <Clock className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
              <span className="font-medium text-[var(--text-muted)]">Elapsed</span>
              <span className="font-extrabold font-mono text-emerald-600 dark:text-emerald-400 tabular-nums">
                {formatDurationClock(job.elapsed_seconds)}
              </span>
            </div>

            <span className="h-3.5 w-px bg-[var(--border-color)]" />

            <div className="flex items-center gap-1.5">
              <Hourglass className="w-3.5 h-3.5 text-amber-500" />
              <span className="font-medium text-[var(--text-muted)]">ETA</span>
              <span className="font-extrabold font-mono text-amber-600 dark:text-amber-400 tabular-nums">
                {formatEtaDisplay(job.eta_seconds)}
              </span>
            </div>

            {job.stage_eta_seconds != null && job.stage_eta_seconds > 0 && (
              <>
                <span className="h-3.5 w-px bg-[var(--border-color)]" />
                <div className="flex items-center gap-1.5">
                  <span className="font-medium text-[var(--text-muted)]">Stage ETA</span>
                  <span className="font-extrabold font-mono text-sky-600 dark:text-sky-400 tabular-nums">
                    ~{formatMlSeconds(job.stage_eta_seconds)}
                  </span>
                </div>
              </>
            )}

            {job.estimated_total_seconds != null && job.estimated_total_seconds > 0 && (
              <>
                <span className="h-3.5 w-px bg-[var(--border-color)]" />
                <div className="flex items-center gap-1.5">
                  <span className="font-medium text-[var(--text-muted)]">ML Est.</span>
                  <span className="font-extrabold font-mono text-[var(--accent-main)] tabular-nums">
                    ~{formatMlSeconds(job.estimated_total_seconds)}
                  </span>
                </div>
              </>
            )}
          </div>

          {(job.estimated_detector_seconds || job.estimated_sequence_seconds) ? (
            <p className="text-[11px] font-mono text-[var(--text-muted)] -mt-2">
              {job.estimated_detector_seconds
                ? `Detector ~${formatMlSeconds(job.estimated_detector_seconds)}`
                : ''}
              {job.estimated_detector_seconds && job.estimated_sequence_seconds ? ' · ' : ''}
              {job.estimated_sequence_seconds
                ? `Sequence ~${formatMlSeconds(job.estimated_sequence_seconds)}`
                : ''}
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
};
