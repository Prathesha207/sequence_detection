import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CheckCircle2, Crop, RefreshCw, RotateCcw } from 'lucide-react';
import type { TrainingRoi, TrainingVideoMetadata } from '../../types/trainingTypes';

interface TrainingVideoCardProps {
  videoUrl: string;
  videoName: string | null;
  metadata: TrainingVideoMetadata | null;
  roi: TrainingRoi | null;
  onChangeRoi: (roi: TrainingRoi | null) => void;
  onRoiInvalid?: (message: string) => void;
  onMetadataLoaded: (e: React.SyntheticEvent<HTMLVideoElement>) => void;
  onReplaceVideo: () => void;
  replaceLabel?: string;
}

interface FittedRect {
  left: number;
  top: number;
  width: number;
  height: number;
  naturalWidth: number;
  naturalHeight: number;
}

const MIN_ROI_PX = 32;

export const TrainingVideoCard: React.FC<TrainingVideoCardProps> = ({
  videoUrl,
  videoName,
  metadata,
  roi,
  onChangeRoi,
  onRoiInvalid,
  onMetadataLoaded,
  onReplaceVideo,
  replaceLabel = 'Replace Video',
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLDivElement>(null);

  const [isDrawing, setIsDrawing] = useState(false);
  const [dragOrigin, setDragOrigin] = useState<[number, number] | null>(null);
  const [draftRoi, setDraftRoi] = useState<TrainingRoi | null>(null);
  const [videoRect, setVideoRect] = useState<FittedRect | null>(null);

  const syncVideoRect = useCallback(() => {
    const container = containerRef.current;
    const video = videoRef.current;
    if (!container || !video) {
      setVideoRect(null);
      return;
    }
    const natW = video.videoWidth || metadata?.width || 0;
    const natH = video.videoHeight || metadata?.height || 0;
    if (natW <= 0 || natH <= 0) {
      setVideoRect(null);
      return;
    }
    const cRect = container.getBoundingClientRect();
    const vRect = video.getBoundingClientRect();
    if (vRect.width <= 0 || vRect.height <= 0) {
      setVideoRect(null);
      return;
    }
    const scale = Math.min(vRect.width / natW, vRect.height / natH);
    const width = natW * scale;
    const height = natH * scale;
    const left = vRect.left - cRect.left + (vRect.width - width) / 2;
    const top = vRect.top - cRect.top + (vRect.height - height) / 2;
    setVideoRect({ left, top, width, height, naturalWidth: natW, naturalHeight: natH });
  }, [metadata?.width, metadata?.height]);

  useEffect(() => {
    syncVideoRect();
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(syncVideoRect);
    ro.observe(container);
    window.addEventListener('resize', syncVideoRect);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', syncVideoRect);
    };
  }, [syncVideoRect, videoUrl]);

  useEffect(() => {
    setIsDrawing(false);
    setDragOrigin(null);
    setDraftRoi(null);
  }, [videoUrl]);

  const toVideoPixel = (clientX: number, clientY: number): [number, number] | null => {
    const ov = overlayRef.current;
    if (!ov || !videoRect) return null;
    const r = ov.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    const nx = Math.max(0, Math.min(1, (clientX - r.left) / r.width));
    const ny = Math.max(0, Math.min(1, (clientY - r.top) / r.height));
    return [
      Math.round(nx * videoRect.naturalWidth),
      Math.round(ny * videoRect.naturalHeight),
    ];
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDrawing) return;
    const pt = toVideoPixel(e.clientX, e.clientY);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragOrigin(pt);
    setDraftRoi([pt[0], pt[1], pt[0], pt[1]]);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDrawing || !dragOrigin) return;
    const pt = toVideoPixel(e.clientX, e.clientY);
    if (!pt) return;
    setDraftRoi([
      Math.min(dragOrigin[0], pt[0]),
      Math.min(dragOrigin[1], pt[1]),
      Math.max(dragOrigin[0], pt[0]),
      Math.max(dragOrigin[1], pt[1]),
    ]);
  };

  const finishDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragOrigin) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const finalBox = draftRoi;
    setDragOrigin(null);
    setDraftRoi(null);
    setIsDrawing(false);
    if (!finalBox) return;
    const w = finalBox[2] - finalBox[0];
    const h = finalBox[3] - finalBox[1];
    if (w < MIN_ROI_PX || h < MIN_ROI_PX) {
      onRoiInvalid?.(`ROI must be at least ${MIN_ROI_PX}x${MIN_ROI_PX} pixels (selected ${w}x${h}).`);
      return;
    }
    onChangeRoi(finalBox);
  };

  const activeBox = draftRoi ?? roi;
  const canDrawRoi = Boolean(videoRect && videoRect.naturalWidth >= MIN_ROI_PX && videoRect.naturalHeight >= MIN_ROI_PX);

  return (
    <div className="flex-1 min-w-0 rounded-2xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] p-4 sm:p-5 flex flex-col justify-between">
      <div className="flex flex-col flex-1 min-h-0">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3 shrink-0">
          <h4 className="text-sm font-extrabold text-[var(--text-primary)]">
            Selected Video
          </h4>

          <div className="flex items-center gap-2">
            {canDrawRoi && (
              <button
                type="button"
                onClick={() => setIsDrawing((v) => !v)}
                className={`inline-flex items-center gap-1.5 text-[11px] font-bold px-2.5 py-1 rounded-full border transition-colors cursor-pointer ${
                  isDrawing
                    ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] border-[var(--btn-primary-bg)]'
                    : 'bg-[var(--bg-card)] text-[var(--text-primary)] border-[var(--border-color)] hover:border-[var(--accent-main)]'
                }`}
                title="Drag a rectangle on the video where SOP objects should be detected"
              >
                <Crop className="w-3.5 h-3.5 text-[var(--accent-main)]" />
                <span>{isDrawing ? 'Drag on Video...' : roi ? 'Redraw ROI' : 'Draw ROI'}</span>
              </button>
            )}

            {roi && (
              <button
                type="button"
                onClick={() => {
                  setIsDrawing(false);
                  onChangeRoi(null);
                }}
                className="inline-flex items-center gap-1 text-[11px] font-bold px-2.5 py-1 rounded-full bg-[var(--bg-card)] text-[var(--text-secondary)] border border-[var(--border-color)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
                title="Reset to full frame"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Full Frame</span>
              </button>
            )}

            <div className="inline-flex items-center gap-1.5 text-[11px] font-bold text-emerald-600 bg-emerald-500/10 px-2.5 py-0.5 rounded-full border border-emerald-500/20">
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>Ready</span>
            </div>
          </div>
        </div>

        <div
          ref={containerRef}
          className="relative flex-1 min-h-[260px] rounded-xl overflow-hidden bg-black border border-[var(--border-color)] flex items-center justify-center"
        >
          <video
            ref={videoRef}
            src={videoUrl}
            controls={!isDrawing}
            onLoadedMetadata={(e) => {
              onMetadataLoaded(e);
              requestAnimationFrame(syncVideoRect);
            }}
            className="w-full h-full object-contain"
            playsInline
          />

          {videoRect && (isDrawing || activeBox) && (
            <div
              ref={overlayRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={finishDrag}
              onPointerCancel={finishDrag}
              style={{
                left: `${videoRect.left}px`,
                top: `${videoRect.top}px`,
                width: `${videoRect.width}px`,
                height: `${videoRect.height}px`,
              }}
              className={`absolute overflow-hidden ${
                isDrawing ? 'cursor-crosshair pointer-events-auto z-20' : 'pointer-events-none z-10'
              }`}
            >
              {activeBox && (
                <div
                  style={{
                    left: `${(activeBox[0] / videoRect.naturalWidth) * 100}%`,
                    top: `${(activeBox[1] / videoRect.naturalHeight) * 100}%`,
                    width: `${((activeBox[2] - activeBox[0]) / videoRect.naturalWidth) * 100}%`,
                    height: `${((activeBox[3] - activeBox[1]) / videoRect.naturalHeight) * 100}%`,
                    boxShadow: '0 0 0 9999px rgba(0, 0, 0, 0.52)',
                  }}
                  className="absolute border-2 border-white shadow-sm"
                >
                  <span className="inline-block bg-black/75 text-white text-[10px] font-mono font-bold px-1.5 py-0.5 leading-none">
                    ROI {activeBox[2] - activeBox[0]}×{activeBox[3] - activeBox[1]}
                  </span>
                </div>
              )}

              {isDrawing && !activeBox && (
                <div className="absolute inset-0 bg-black/25 flex items-center justify-center">
                  <span className="px-3 py-1.5 rounded-lg bg-black/75 text-white text-xs font-bold border border-white/25">
                    Click and drag to select detection ROI
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="mt-3 pt-2.5 border-t border-[var(--border-color)] flex items-center justify-between gap-3 shrink-0">
          <div className="min-w-0 flex-1">
            <p
              className="text-xs sm:text-sm font-bold text-[var(--text-primary)] truncate"
              title={videoName || ''}
            >
              {videoName}
            </p>
            <p className="text-xs text-[var(--text-muted)] mt-0.5 font-medium truncate">
              {metadata && metadata.width > 0
                ? `${metadata.width} × ${metadata.height} • `
                : ''}
              {metadata?.sizeFormatted || ''}
              {metadata?.durationFormatted && metadata.durationFormatted !== '--:--'
                ? ` • ${metadata.durationFormatted}`
                : ''}
              {roi
                ? ` • ROI [${roi[0]}, ${roi[1]}, ${roi[2]}, ${roi[3]}]`
                : ''}
            </p>
          </div>

          <button
            type="button"
            onClick={onReplaceVideo}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--border-color)] bg-[var(--bg-card)] text-xs font-bold text-[var(--accent-main)] hover:border-[var(--accent-main)] transition-colors cursor-pointer shrink-0"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{replaceLabel}</span>
          </button>
        </div>
      </div>
    </div>
  );
};
