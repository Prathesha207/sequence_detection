import React from 'react';
import {
  CheckCircle2,
  Circle,
  Loader2,
  AlertTriangle,
  XCircle,
} from 'lucide-react';
import type { TrainingStageInfo } from '../../types/trainingTypes';

interface TrainingStagesChecklistProps {
  stages: TrainingStageInfo[];
  compact?: boolean;
  title?: string;
}

export const formatMlSeconds = (seconds?: number | null): string => {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '';
  const rounded = Math.round(seconds);
  if (rounded < 60) return `${rounded}s`;
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return `${hrs}h ${remMins}m`;
};

const phaseBadgeLabel = (phase?: string): string | null => {
  if (phase === 'detector') return 'Detector';
  if (phase === 'sequence') return 'Sequence';
  if (phase === 'detect') return 'Detect';
  return null;
};

export const TrainingStagesChecklist: React.FC<TrainingStagesChecklistProps> = ({
  stages,
  compact = false,
  title,
}) => {
  if (!stages || stages.length === 0) return null;

  return (
    <div className="w-full shrink-0 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] overflow-hidden text-left">
      {title && (
        <div className="px-3 py-2 border-b border-[var(--border-color)] bg-[var(--bg-card)] flex items-center justify-between gap-2">
          <span className="text-[11px] font-extrabold uppercase tracking-wider text-[var(--text-secondary)]">
            {title}
          </span>
          <span className="text-[10.5px] font-bold text-[var(--text-muted)] tabular-nums">
            {stages.filter((s) => s.status === 'done').length}/{stages.length}
          </span>
        </div>
      )}

      <div className="divide-y divide-[var(--border-color)]/60">
        {stages.map((st, idx) => {
          const isActive = st.status === 'active';
          const isDone = st.status === 'done';
          const isWarn = st.status === 'warning';
          const isFail = st.status === 'failed';
          const phaseTag = !compact ? phaseBadgeLabel(st.phase) : null;

          let rightTime = '';
          if (isDone && st.duration_seconds != null) {
            rightTime = formatMlSeconds(st.duration_seconds);
          } else if (isActive) {
            const parts: string[] = [];
            if (st.sub_progress != null && st.sub_progress > 0) {
              parts.push(`${st.sub_progress}%`);
            }
            const rem = st.stage_eta_seconds ?? st.estimated_seconds;
            if (rem != null && rem > 0) {
              parts.push(`~${formatMlSeconds(rem)}`);
            }
            rightTime = parts.join(' · ');
          } else if (st.estimated_seconds != null && st.estimated_seconds > 0) {
            rightTime = `~${formatMlSeconds(st.estimated_seconds)}`;
          }

          return (
            <div
              key={`${st.phase || 's'}-${st.key}-${idx}`}
              className={`flex items-start justify-between gap-2 ${
                compact ? 'px-2.5 py-1.5' : 'px-3.5 py-2'
              } ${
                isActive
                  ? 'bg-[var(--accent-pond-subtle)]/70'
                  : isFail
                    ? 'bg-[var(--status-bad-bg)]/40'
                    : ''
              }`}
            >
              <div className="flex items-start gap-2 min-w-0 flex-1">
                <div className="mt-0.5 shrink-0">
                  {isDone ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                  ) : isActive ? (
                    <Loader2 className="w-3.5 h-3.5 text-[var(--accent-main)] animate-spin" />
                  ) : isWarn ? (
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                  ) : isFail ? (
                    <XCircle className="w-3.5 h-3.5 text-rose-500" />
                  ) : (
                    <Circle className="w-3.5 h-3.5 text-[var(--text-muted)]/60" />
                  )}
                </div>

                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="text-[10px] font-mono font-bold text-[var(--text-muted)] tabular-nums shrink-0">
                      {idx + 1}.
                    </span>
                    <span
                      title={st.title || st.key}
                      className={`${
                        compact ? 'text-[10.5px]' : 'text-xs'
                      } font-semibold truncate flex-1 min-w-0 ${
                        isActive
                          ? 'text-[var(--text-primary)] font-bold'
                          : isDone
                            ? 'text-[var(--text-primary)]'
                            : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      {st.title || st.key}
                    </span>
                    {phaseTag && (
                      <span className="px-1.5 py-0.5 rounded bg-[var(--bg-card)] border border-[var(--border-color)] text-[9px] font-bold uppercase tracking-wider text-[var(--text-muted)] shrink-0">
                        {phaseTag}
                      </span>
                    )}
                  </div>
                  {!compact && isActive && st.description && st.description !== st.title && (
                    <p className="text-[10.5px] text-[var(--text-muted)] truncate mt-0.5">
                      {st.description}
                    </p>
                  )}
                </div>
              </div>

              {rightTime && (
                <span className="text-[10px] font-mono font-semibold text-[var(--text-secondary)] tabular-nums shrink-0 mt-0.5">
                  {rightTime}
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
