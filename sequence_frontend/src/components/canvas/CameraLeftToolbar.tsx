import React from 'react';
import { Video, VideoOff, Disc, Square, Loader2, Play, Sparkles } from 'lucide-react';

interface CameraLeftToolbarProps {
  /** 'camera' shows Stream toggle + Record + Inference + Training; 'video' shows Inference + Training only. */
  variant?: 'camera' | 'video';
  appMode?: 'inference' | 'training';
  onModeChange?: (mode: 'inference' | 'training') => void;
  isStreaming?: boolean;
  isRecording?: boolean;
  isSavingRecording?: boolean;
  recordingDuration?: number;
  isRunning?: boolean;
  isStartingInference?: boolean;
  onToggleStream?: () => void;
  onStartStream?: () => void;
  onStopStream?: () => void;
  onToggleRecording?: () => void;
  onStartInference?: () => void;
  onStopInference?: () => void;
  recordTooltip?: string;
}

const formatTime = (totalSeconds: number = 0) => {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
};

export const CameraLeftToolbar: React.FC<CameraLeftToolbarProps> = ({
  variant = 'camera',
  appMode = 'inference',
  onModeChange,
  isStreaming = false,
  isRecording = false,
  isSavingRecording = false,
  recordingDuration = 0,
  isRunning = false,
  isStartingInference = false,
  onToggleStream,
  onStartStream,
  onStopStream,
  onToggleRecording,
  onStartInference,
  onStopInference,
  recordTooltip = 'Record Video',
}) => {
  const isCameraVariant = variant === 'camera';
  const isInferenceMode = appMode === 'inference';
  const isTrainingMode = appMode === 'training';

  const handleStreamToggle = () => {
    if (onToggleStream) {
      onToggleStream();
    } else if (isStreaming) {
      onStopStream?.();
    } else {
      onStartStream?.();
    }
  };

  const handleInferenceClick = () => {
    if (!isInferenceMode) {
      onModeChange?.('inference');
      if (isCameraVariant && !isRunning && !isRecording && !isSavingRecording && !isStartingInference) {
        onStartInference?.();
      }
      return;
    }
    if (isRunning) {
      onStopInference?.();
    } else if (isCameraVariant && !isRecording && !isSavingRecording && !isStartingInference) {
      onStartInference?.();
    }
  };

  const handleTrainingClick = () => {
    if (isRunning || isRecording || isSavingRecording) return;
    onModeChange?.('training');
  };

  const streamDisabled = isRecording || isSavingRecording || isRunning;
  const recordDisabled = isSavingRecording || isRunning;
  const infDisabled =
    isCameraVariant &&
    (isRecording || isSavingRecording || isStartingInference) &&
    !isRunning;
  const trainDisabled = isRunning || isRecording || isSavingRecording;

  return (
    <div
      onClick={(e) => e.stopPropagation()}
      className="absolute left-6 sm:left-7 top-1/2 -translate-y-1/2 z-30 flex flex-col items-center gap-1.5 p-1.5 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border border-[var(--border-color)] shadow-md select-none"
    >
      {isCameraVariant && (
        <>
          {/* 1. Single Stream Start / Stop Toggle */}
          <button
            type="button"
            disabled={streamDisabled}
            onClick={handleStreamToggle}
            aria-label={isStreaming ? 'Stop Stream' : 'Start Stream'}
            className={`group/tb relative w-9 h-9 rounded-lg flex items-center justify-center border transition-all ${streamDisabled
                ? 'bg-[var(--bg-card-subtle)] text-[var(--text-muted)] border-[var(--border-color)] opacity-45 cursor-not-allowed'
                : isStreaming
                  ? 'bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/30 hover:bg-rose-600 hover:text-white hover:border-rose-600 cursor-pointer active:scale-95'
                  : 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/30 hover:bg-emerald-600 hover:text-white hover:border-emerald-600 cursor-pointer active:scale-95'
              }`}
          >
            {isStreaming ? (
              <VideoOff className="w-4 h-4 stroke-[2]" />
            ) : (
              <Video className="w-4 h-4 stroke-[2]" />
            )}
            <span className="pointer-events-none opacity-0 group-hover/tb:opacity-100 transition-opacity absolute left-12 whitespace-nowrap px-2.5 py-1 rounded-md text-xs font-semibold bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] shadow-md">
              {isStreaming ? 'Stop Stream' : 'Start Stream'}
            </span>
          </button>

          {/* 2. Record / Stop Recording */}
          {onToggleRecording && (
            <button
              type="button"
              disabled={recordDisabled}
              onClick={onToggleRecording}
              aria-label={isRecording ? 'Stop Recording' : recordTooltip}
              className={`group/tb relative w-9 h-9 rounded-lg flex items-center justify-center border transition-all ${recordDisabled
                  ? 'bg-[var(--bg-card-subtle)] text-[var(--text-muted)] border-[var(--border-color)] cursor-not-allowed opacity-45'
                  : isRecording
                    ? 'bg-rose-600 text-white border-rose-600 shadow-sm animate-pulse cursor-pointer active:scale-95'
                    : 'bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/30 hover:bg-rose-600 hover:text-white hover:border-rose-600 cursor-pointer active:scale-95'
                }`}
            >
              {isSavingRecording ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : isRecording ? (
                <Square className="w-3.5 h-3.5 fill-current" />
              ) : (
                <Disc className="w-4 h-4 stroke-[2]" />
              )}
              <span className="pointer-events-none opacity-0 group-hover/tb:opacity-100 transition-opacity absolute left-12 whitespace-nowrap px-2.5 py-1 rounded-md text-xs font-semibold bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] shadow-md">
                {isRecording ? `Stop (${formatTime(recordingDuration)})` : 'Record'}
              </span>
            </button>
          )}

          <div className="w-6 h-px bg-[var(--border-color)] my-0.5" />
        </>
      )}

      {/* 3. Inference Button (both Camera & Offline Video) */}
      <button
        type="button"
        disabled={infDisabled}
        onClick={handleInferenceClick}
        aria-label={isRunning ? 'Stop Inference' : 'Inference'}
        className={`group/tb relative w-9 h-9 rounded-lg flex items-center justify-center border transition-all ${infDisabled
            ? 'bg-[var(--bg-card-subtle)] text-[var(--text-muted)] border-[var(--border-color)] opacity-45 cursor-not-allowed'
            : isRunning && isInferenceMode
              ? 'bg-rose-600 text-white border-rose-600 shadow-sm hover:bg-rose-700 cursor-pointer active:scale-95'
              : isInferenceMode
                ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] border-[var(--btn-primary-bg)] shadow-xs cursor-pointer active:scale-95'
                : 'bg-[var(--accent-pond-subtle)] text-[var(--accent-main)] border-[var(--accent-main)]/35 hover:bg-[var(--btn-primary-bg)] hover:text-[var(--btn-primary-text)] hover:border-[var(--btn-primary-bg)] cursor-pointer active:scale-95'
          }`}
      >
        {isStartingInference ? (
          <Loader2 className="w-4 h-4 animate-spin" />
        ) : isRunning && isInferenceMode ? (
          <Square className="w-3.5 h-3.5 fill-current" />
        ) : (
          <Play className="w-4 h-4 fill-current" />
        )}
        <span className="pointer-events-none opacity-0 group-hover/tb:opacity-100 transition-opacity absolute left-12 whitespace-nowrap px-2.5 py-1 rounded-md text-xs font-semibold bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] shadow-md">
          {isRunning && isInferenceMode ? 'Stop Inference' : 'Inference'}
        </span>
      </button>

      {/* 4. Training Button (both Camera & Offline Video) */}
      <button
        type="button"
        disabled={trainDisabled}
        onClick={handleTrainingClick}
        aria-label="Training"
        className={`group/tb relative w-9 h-9 rounded-lg flex items-center justify-center border transition-all ${trainDisabled
            ? 'bg-[var(--bg-card-subtle)] text-[var(--text-muted)] border-[var(--border-color)] opacity-45 cursor-not-allowed'
            : isTrainingMode
              ? 'bg-amber-500 text-white border-amber-500 shadow-xs cursor-pointer active:scale-95'
              : 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/30 hover:bg-amber-500 hover:text-white hover:border-amber-500 cursor-pointer active:scale-95'
          }`}
      >
        <Sparkles className="w-4 h-4 stroke-[2]" />
        <span className="pointer-events-none opacity-0 group-hover/tb:opacity-100 transition-opacity absolute left-12 whitespace-nowrap px-2.5 py-1 rounded-md text-xs font-semibold bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] shadow-md">
          Training
        </span>

      </button>
    </div>
  );
};
