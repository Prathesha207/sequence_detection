import React from 'react';
import { Camera, UploadCloud } from 'lucide-react';


interface CameraStandbyCardProps {
  onStartStream?: () => void;
  onSwitchToVideo?: () => void;
  onUploadTrainingVideo?: () => void;
  onCanvasClick?: (e: React.MouseEvent<HTMLDivElement>) => void;
  mode?: 'inference' | 'training';
}

export const CameraStandbyCard: React.FC<CameraStandbyCardProps> = ({
  onUploadTrainingVideo,
  onCanvasClick,
  mode = 'inference',
}) => {
  const isTraining = mode === 'training';

  return (
    <div
      onClick={onCanvasClick}
      className="absolute inset-0 w-full h-full p-2.5 sm:p-3.5 rounded-3xl z-10 select-none flex flex-col items-center justify-center"
      style={{ backgroundColor: 'var(--bg-card)' }}
    >
      <div
        className="w-full h-full rounded-[14px] border-2 border-dashed border-[var(--border-color)] flex flex-col items-center justify-center text-center p-4 sm:p-6 overflow-y-auto hidden-scrollbar"
        style={{ backgroundColor: 'var(--bg-card)' }}
      >
        {/* Standalone Icon matching Image 1 style - NO box */}
        <div className={`mb-2 sm:mb-3 shrink-0 ${isTraining ? 'text-amber-500' : 'text-[var(--accent-pond)]'}`}>
          <Camera className="w-10 h-10 sm:w-12 sm:h-12 lg:w-14 lg:h-14 stroke-[1.75]" />
        </div>

        {/* Status Badge: theme style, not a round pill */}
        <div
          className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3.5 py-1 rounded-lg border text-[10px] sm:text-xs font-mono font-semibold mb-2.5 shadow-xs ${
            isTraining
              ? 'bg-amber-500/10 border-amber-500/30 text-amber-600 dark:text-amber-400'
              : 'bg-[var(--status-normal-bg)] border-[var(--status-normal-border)] text-[var(--status-normal-text)]'
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full animate-pulse ${
              isTraining ? 'bg-amber-500' : 'bg-[var(--status-normal-text)]'
            }`}
          />
          {isTraining ? 'TRAINING MODE • CAMERA CONNECTED' : 'OAK-D CAMERA CONNECTED'}
        </div>

        <h3 className="text-lg sm:text-xl lg:text-2xl font-bold text-[var(--text-primary)] mb-1 sm:mb-2 shrink-0">
          {isTraining ? 'Camera Ready for Training' : 'Camera Feed in Standby'}
        </h3>
        <p className="text-xs sm:text-sm lg:text-base text-[var(--text-secondary)] max-w-md leading-relaxed font-medium">
          {isTraining
            ? 'Hardware connection is active. Use the left toolbar to record a clip or upload a saved video for training.'
            : 'Hardware connection is active. Use the left toolbar controls to start streaming, recording, or running real-time AI inference.'}
        </p>

        {isTraining && onUploadTrainingVideo && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onUploadTrainingVideo();
            }}
            className="mt-4 inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[var(--btn-primary-bg)] hover:bg-[var(--btn-primary-hover)] text-[var(--btn-primary-text)] text-xs font-bold shadow-xs transition-all cursor-pointer active:scale-95"
          >
            <UploadCloud className="w-4 h-4" />
            <span>Upload Video for Training</span>
          </button>
        )}
      </div>
    </div>
  );
};
