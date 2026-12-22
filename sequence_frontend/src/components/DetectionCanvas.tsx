import React, { useRef, useEffect, useState, useMemo, useCallback } from 'react';
import type { DetectionBox, StreamSourceType, AnomalyStatus, CameraConfig } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { showToast } from '../lib/toast';
import { useInferenceStore } from '../store/inferenceStore';

import { cameraService } from './service/cameraService';

import { Loader2 } from 'lucide-react';

// Extracted Canvas Components
import { BoundingBoxOverlay } from './canvas/BoundingBoxOverlay';
import { VideoUploadCard } from './canvas/VideoUploadCard';
import { CameraOfflineCard } from './canvas/CameraOfflineCard';
import { CameraStandbyCard } from './canvas/CameraStandbyCard';
import { CameraLeftToolbar } from './canvas/CameraLeftToolbar';
import { CanvasSourceMenu } from './canvas/CanvasSourceMenu';
import { TopToolbar } from './canvas/TopToolbar';
import { StatusBar } from './canvas/StatusBar';
import { LoadingOverlay } from './canvas/LoadingOverlay';
import { CanvasVerdictOverlay } from './canvas/CanvasVerdictOverlay';

// Extracted Canvas Hooks
import { useFullscreen } from '../hooks/useFullscreen';
import { useContainerFit } from '../hooks/useContainerFit';
import { useVideoUpload } from '../hooks/useVideoUpload';


interface DetectionCanvasProps {
  detections: DetectionBox[];
  setDetections?: React.Dispatch<React.SetStateAction<DetectionBox[]>>;
  anomalyStatus: AnomalyStatus;
  feedMode: 'raw' | 'inference';
  onFeedModeChange: (mode: 'raw' | 'inference') => void;
  isRunning: boolean;
  isStarting?: boolean;
  onToggleRunning?: () => void;
  onStopInference?: () => void;
  onResumeInference?: () => void;
  isStreaming?: boolean;
  onStartStream?: () => void;
  onStopStream?: () => void;
  isRecording?: boolean;
  isSavingRecording?: boolean;
  recordingDuration?: number;
  onToggleRecording?: () => void;
  onRequestSwitchMode?: (type: StreamSourceType) => void;
  fps: number;
  sourceType: StreamSourceType;
  customVideoUrl?: string;
  videoSessionId?: string | null;
  customVideoName?: string;
  selectedDetectionId: string | null;
  onSelectDetection: (id: string | null) => void;
  onCustomVideoUploaded?: (videoUrl: string, fileName: string, sessionId?: string, isCameraRecording?: boolean) => void | Promise<void>;
  onClearCustomVideo?: () => void;
  cameraStartingState?: 'idle' | 'waking_camera' | 'waiting_frame' | 'ready';
  onCameraDeviceChange?: (active: boolean) => void;
  videoDimensions?: { width: number; height: number } | null;
  isCameraConnected?: boolean;
  initialUploadFile?: File;
  isBackendConnected?: boolean;
  onRegisterTriggerUpload?: (trigger: () => void) => void;
  lastCameraFrame?: string;
  lastVideoFrame?: string;
  onCaptureVideoFrame?: (frame: string) => void;
  onCaptureCameraFrame?: (frame: string) => void;
  onRetryConnection?: () => void;
  framesProcessed?: number;
  cameraRecordSessionId?: string | null;
  cameraRecordUrl?: string;
  cameraRecordName?: string;
  onClearCameraRecord?: () => void;
  cameraTargetFps?: number;
  recordingFormat?: 'AVI' | 'MP4' | 'FFV1';
  recordedFile?: File | null;
  clearRecording?: () => void;
  cameraError?: string | null;
  cameraConfig?: CameraConfig;
  onOpenCameraSettings?: () => void;
  appMode?: 'inference' | 'training';
  onModeChange?: (mode: 'inference' | 'training') => void;
  onToggleStream?: () => void;
  onDisconnectCamera?: () => void;
}

export const DetectionCanvas: React.FC<DetectionCanvasProps> = ({
  detections,
  setDetections: _setDetections,
  anomalyStatus,
  feedMode,
  onFeedModeChange,
  isRunning,
  isStarting,
  onToggleRunning,
  onStopInference,
  onResumeInference,
  isStreaming = false,
  onStartStream,
  onStopStream,
  isRecording = false,
  isSavingRecording = false,
  recordingDuration = 0,
  onToggleRecording,
  onRequestSwitchMode,
  fps,
  sourceType,
  customVideoUrl,
  videoSessionId,
  customVideoName,
  selectedDetectionId,
  onSelectDetection,
  onCustomVideoUploaded,
  onClearCustomVideo,
  cameraStartingState = 'ready',
  onCameraDeviceChange,
  videoDimensions,
  isCameraConnected = false,
  initialUploadFile,
  isBackendConnected = true,
  onRegisterTriggerUpload,
  lastCameraFrame,
  lastVideoFrame,
  onCaptureVideoFrame,
  onCaptureCameraFrame,
  onRetryConnection,
  framesProcessed = 0,
  cameraRecordSessionId,
  cameraRecordUrl,
  cameraRecordName,
  onClearCameraRecord,
  cameraTargetFps,
  recordingFormat = 'MP4',
  recordedFile,
  clearRecording,
  cameraError,
  cameraConfig,
  onOpenCameraSettings,
  appMode = 'inference',
  onModeChange,
  onToggleStream,
  onDisconnectCamera,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const cameraImgRef = useRef<HTMLImageElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [showHUD, setShowHUD] = useState(true);
  const [showAllBoxes, setShowAllBoxes] = useState<boolean>(false);
  const [videoAspect, setVideoAspect] = useState<number | null>(null);
  const [isFirstFrameLoaded, setIsFirstFrameLoaded] = useState<boolean>(false);
  const [streamCacheBuster, setStreamCacheBuster] = useState<number>(Date.now());
  const [streamError, setStreamError] = useState<boolean>(false);
  const retryTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
    };
  }, []);

  const backendStats = useInferenceStore((state) => state.stats);
  const canvasVerdict = useInferenceStore((state) => state.canvasVerdict);
  const setCanvasVerdict = useInferenceStore((state) => state.setCanvasVerdict);

  const isVideoSource = sourceType === 'uploaded-video';
  const isCameraSource = sourceType === 'oak-camera' || sourceType === 'webcam';
  const hasCameraRecording = isCameraSource && Boolean(cameraRecordSessionId);
  const hasActiveVideo = isVideoSource && !!customVideoUrl;
  const isWaitingForVideo = isVideoSource && !hasActiveVideo;
  const isCameraOffline = isCameraSource && !isCameraConnected && !hasCameraRecording;

  // Ensure stream connects cleanly when streaming starts or video/recording changes.
  // Avoid tearing down an already-live MJPEG camera stream just because inference started/stopped.
  useEffect(() => {
    if (!isCameraSource || hasCameraRecording) {
      setStreamCacheBuster(Date.now());
      if (isRunning) setShowAllBoxes(false);
    }
  }, [isRunning, isCameraSource, videoSessionId, cameraRecordSessionId, hasCameraRecording]);

  useEffect(() => {
    if (isCameraSource && !hasCameraRecording && isStreaming) {
      setStreamCacheBuster(Date.now());
    }
  }, [isCameraSource, hasCameraRecording, isStreaming]);

  const effectiveFramesProcessed = framesProcessed || (typeof backendStats?.frame === 'number' ? backendStats.frame : 0);
  const hasInferenceResult = (effectiveFramesProcessed > 0 || detections.length > 0) && detections.length > 0;

  const hasDetections = Boolean(
    detections.length > 0 ||
    (backendStats?.detections && backendStats.detections.length > 0)
  );

  // Reset overlay state whenever inference stops or video is cleared so new runs start cleanly
  useEffect(() => {
    if (!isRunning || !videoSessionId) {
      setIsFirstFrameLoaded(false);
    }
    if (!hasActiveVideo && !hasCameraRecording) {
      setVideoAspect(null);
    }
  }, [isRunning, videoSessionId, cameraRecordSessionId, hasActiveVideo, hasCameraRecording]);

  // Keep "Inference is Running..." visible until initial detections arrive, then reveal the frame!
  useEffect(() => {
    if (isRunning && !isFirstFrameLoaded) {
      if (hasDetections) {
        setIsFirstFrameLoaded(true);
      } else if (effectiveFramesProcessed >= 15) {
        setIsFirstFrameLoaded(true);
      }
    }
  }, [isRunning, isFirstFrameLoaded, hasDetections, effectiveFramesProcessed]);

  // Safety fallback: if no detections exist in the scene, reveal video after 3.5s
  useEffect(() => {
    if (isRunning && !isFirstFrameLoaded) {
      const timer = setTimeout(() => {
        setIsFirstFrameLoaded(true);
      }, 3500);
      return () => clearTimeout(timer);
    }
  }, [isRunning, isFirstFrameLoaded]);

  const isOverlayShowing =
    Boolean(isStarting) ||
    Boolean(isCameraSource && !hasCameraRecording && isCameraConnected && cameraStartingState !== 'ready') ||
    Boolean((isVideoSource || hasCameraRecording) && (hasActiveVideo || hasCameraRecording) && isRunning && !isFirstFrameLoaded);

  const isHandPresent = detections.some((d) => d.species.toLowerCase() === 'hand');

  const isSceneAnomaly = anomalyStatus?.isAnomaly === true;

  // Hooks
  const { isFullscreen, toggleFullscreen } = useFullscreen(containerRef);
  const { fittedRect } = useContainerFit(containerRef, canvasRef, videoAspect, videoDimensions, isCameraSource);
  const { uploadProgress, isSelectingVideo, handleFileInputChange, handleSelectVideoAndStart } = useVideoUpload(fileInputRef, 5, onCustomVideoUploaded, recordedFile, clearRecording, initialUploadFile);
  const handleCanvasClick = useCallback(() => {
    onSelectDetection(null);
  }, [onSelectDetection]);

  useEffect(() => {
    if (onRegisterTriggerUpload) {
      onRegisterTriggerUpload(handleSelectVideoAndStart);
    }
  }, [handleSelectVideoAndStart, onRegisterTriggerUpload]);

  // Clear stale bounding boxes when inference starts in video/camera mode
  useEffect(() => {
    if (isRunning) setShowAllBoxes(false);
  }, [isRunning]);

  useEffect(() => {
    if (backendStats?.status === 'stopped' && !isRunning && (!isCameraSource || hasCameraRecording)) {
      setStreamCacheBuster(Date.now());
    }
  }, [backendStats?.status, isRunning, isCameraSource, hasCameraRecording]);

  // When window is un-minimized or focused, refresh static/video stream URL (skip live camera if already streaming cleanly)
  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        if (!isCameraSource || hasCameraRecording || streamError) {
          setStreamCacheBuster(Date.now());
        }
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('focus', handleVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('focus', handleVisibilityChange);
    };
  }, [isCameraSource, hasCameraRecording, streamError]);

  const effectiveVideoUrl = useMemo(() => {
    if (!hasActiveVideo) return undefined;
    if (videoSessionId) {
      if (isRunning) {
        return `${getApiBaseUrl()}/video/stream/${videoSessionId}?t=${streamCacheBuster}`;
      }
      return `${getApiBaseUrl()}/video/last_frame/${videoSessionId}?t=${streamCacheBuster}`;
    }
    return customVideoUrl;
  }, [customVideoUrl, hasActiveVideo, isRunning, videoSessionId, streamCacheBuster]);

  useEffect(() => {
    setStreamError(false);
    if (!hasActiveVideo && retryTimeoutRef.current) {
      clearTimeout(retryTimeoutRef.current);
      retryTimeoutRef.current = null;
    }
  }, [effectiveVideoUrl, streamCacheBuster, isRunning, sourceType, hasActiveVideo]);

  const activeLastFrame = isCameraSource ? lastCameraFrame : lastVideoFrame;
  const fallbackLastFrameUrl = !isRunning && isVideoSource && videoSessionId
    ? `${getApiBaseUrl()}/video/last_frame/${videoSessionId}?t=${streamCacheBuster}`
    : undefined;
  const effectiveBackdrop = activeLastFrame || fallbackLastFrameUrl;
  const showSyncedLiveMlFrame =
    isCameraSource && !hasCameraRecording && isRunning && feedMode !== 'raw' && Boolean(lastCameraFrame);

  // Refresh MJPEG stream URL when returning from ML-synced live frames back to 30 FPS preview
  const prevShowSyncedRef = useRef(false);
  useEffect(() => {
    if (prevShowSyncedRef.current && !showSyncedLiveMlFrame && isCameraSource && !hasCameraRecording && isStreaming) {
      setStreamCacheBuster(Date.now());
    }
    prevShowSyncedRef.current = showSyncedLiveMlFrame;
  }, [showSyncedLiveMlFrame, isCameraSource, hasCameraRecording, isStreaming]);

  const captureFrame = useCallback(() => {
    const img = cameraImgRef.current;
    if (!img || !img.naturalWidth || !img.naturalHeight) return;
    try {
      const offscreen = document.createElement('canvas');
      offscreen.width = img.naturalWidth;
      offscreen.height = img.naturalHeight;
      const ctx = offscreen.getContext('2d');
      if (ctx) {
        ctx.drawImage(img, 0, 0);
        const dataUrl = offscreen.toDataURL('image/jpeg', 0.85);
        if (dataUrl && dataUrl.length > 200) {
          if (isCameraSource) {
            onCaptureCameraFrame?.(dataUrl);
          } else {
            onCaptureVideoFrame?.(dataUrl);
          }
        }
      }
    } catch {
      // Ignore if tainted or cross-origin canvas security restriction
    }
  }, [isCameraSource, onCaptureCameraFrame, onCaptureVideoFrame]);

  // When inference stops, capture the current frame
  useEffect(() => {
    if (!isRunning && (videoSessionId || hasActiveVideo)) {
      const timer = setTimeout(() => {
        captureFrame();
      }, 100);
      return () => clearTimeout(timer);
    }
  }, [isRunning, videoSessionId, hasActiveVideo, captureFrame]);

  // Reset states on source change
  useEffect(() => {
    setVideoAspect(null);
  }, [effectiveVideoUrl, hasActiveVideo, sourceType]);

  useEffect(() => {
    if (isRunning) {
      setIsFirstFrameLoaded(false);
      // Fallback timeout: ensure overlay stays visible while stream connects and frames buffer
      const timer = setTimeout(() => {
        setIsFirstFrameLoaded(true);
      }, 15000);
      return () => clearTimeout(timer);
    }
  }, [isRunning]);

  // Once backend starts processing frames or detections arrive, mark first frame loaded immediately
  useEffect(() => {
    if ((typeof backendStats?.frame === 'number' && backendStats.frame > 0) || detections.length > 0) {
      setIsFirstFrameLoaded(true);
    }
    if (backendStats?.video_width && backendStats?.video_height) {
      setVideoAspect(backendStats.video_width / backendStats.video_height);
    }
  }, [backendStats?.frame, backendStats?.video_width, backendStats?.video_height, detections.length]);

  // Video autoplay behavior for local preview
  useEffect(() => {
    if (!videoRef.current) return;
    if (hasActiveVideo && !videoSessionId) {
      videoRef.current.muted = true;
      videoRef.current.play().catch(() => { });
    } else {
      videoRef.current.pause();
    }
  }, [hasActiveVideo, customVideoUrl, videoSessionId]);

  return (
    <div
      ref={containerRef}
      id="detection-hero-viewport"
      className={`relative w-full flex-1 h-full min-h-[350px] lg:min-h-0 overflow-hidden border select-none group transition-colors duration-200 ${isFullscreen ? 'rounded-none border-none' : 'rounded-3xl'
        } ${isHandPresent && !isOverlayShowing
          ? 'border-amber-500'
          : 'border-[var(--border-color)] shadow-sm'
        }`}
      style={{
        backgroundColor: (isWaitingForVideo || (!isCameraConnected && isCameraSource)) ? 'var(--bg-card)' : '#000000',
        ...(isFullscreen ? { width: '100%', height: '100%', minHeight: '100vh', maxHeight: '100vh' } : {})
      }}
    >
      <input type="file" ref={fileInputRef} onChange={handleFileInputChange} accept="video/*" className="hidden" />

      {/* Video Upload Card (interactive upload trigger card) */}
      {isWaitingForVideo && (
        <VideoUploadCard
          uploadProgress={uploadProgress}
          isSelectingVideo={isSelectingVideo}
          isBackendConnected={isBackendConnected}
          onCardClick={() => {
            fileInputRef.current?.click();
          }}
        />
      )}

      {isCameraSource && !hasCameraRecording && !isCameraConnected && (
        <CameraOfflineCard
          onSwitchToVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onRetryConnection={onRetryConnection || (async () => {
            try {
              await cameraService.start();
              await cameraService.startStream();
            } catch (e) {
              console.error('Retry connection failed:', e);
              window.location.reload();
            }
          })}
          onOpenCameraSettings={onOpenCameraSettings}
          hasConfiguredCamera={Boolean(cameraConfig?.id)}
          configuredCameraLabel={
            cameraConfig?.sourceName
              ? `${cameraConfig.sourceName}${cameraConfig.ipAddress ? ` (${cameraConfig.ipAddress})` : ''}`
              : undefined
          }
          onCanvasClick={handleCanvasClick}
          errorMessage={cameraError}
        />
      )}

      {isCameraSource && !hasCameraRecording && isCameraConnected && !isStreaming && (
        <CameraStandbyCard
          onStartStream={onStartStream}
          onSwitchToVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onCanvasClick={handleCanvasClick}
        />
      )}

      {/* 2 & 3. VIDEO & CAMERA VIEWPORT WITH TRUE ASPECT RATIO */}
      {(hasActiveVideo || hasCameraRecording || (isCameraSource && isCameraConnected && isStreaming)) && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-auto bg-black">
          <div className="relative shrink-0" style={fittedRect} onClick={handleCanvasClick}>
            {/* BACKDROP: Cached, stopped, or 1-to-1 ML-matched frame */}
            {effectiveBackdrop && (
              <img
                src={effectiveBackdrop}
                className="absolute inset-0 z-0 h-full w-full pointer-events-none rounded bg-black object-contain"
                alt=""
                onLoad={(e) => {
                  const tgt = e.target as HTMLImageElement;
                  if (tgt.naturalWidth && tgt.naturalHeight) {
                    const aspect = tgt.naturalWidth / tgt.naturalHeight;
                    setVideoAspect((prev) => (prev !== aspect ? aspect : prev));
                  }
                  setIsFirstFrameLoaded(true);
                }}
              />
            )}

            {/* STREAM VIEWPORT: 30 FPS MJPEG preview when idle or in raw mode; hidden during live camera inference so exact ML frame matches boxes 1-to-1 */}
            {(videoSessionId || cameraRecordSessionId || (isCameraSource && !showSyncedLiveMlFrame)) ? (
              <img
                ref={cameraImgRef}
                crossOrigin="anonymous"
                src={
                  hasCameraRecording
                    ? (isRunning
                      ? `${getApiBaseUrl()}/video/stream/${cameraRecordSessionId}?t=${streamCacheBuster}`
                      : `${getApiBaseUrl()}/video/last_frame/${cameraRecordSessionId}?t=${streamCacheBuster}`)
                    : isCameraSource
                      ? `${getApiBaseUrl()}/oak/inference/stream/live?t=${streamCacheBuster}`
                      : effectiveVideoUrl
                }
                className={`absolute inset-0 z-0 h-full w-full pointer-events-none rounded bg-black object-contain ${streamError && effectiveBackdrop ? 'opacity-0' : 'opacity-100'
                  }`}
                alt=""
                onLoad={(e) => {
                  const tgt = e.target as HTMLImageElement;
                  if (tgt.naturalWidth && tgt.naturalHeight) {
                    const aspect = tgt.naturalWidth / tgt.naturalHeight;
                    setVideoAspect((prev) => (prev !== aspect ? aspect : prev));
                  }
                  setStreamError(false);
                  setIsFirstFrameLoaded((prev) => (!prev ? true : prev));
                  // Avoid synchronous 1080p canvas toDataURL encoding on every live MJPEG frame
                  if (!isRunning && (!isCameraSource || hasCameraRecording || !lastCameraFrame)) {
                    captureFrame();
                  }
                }}
                onError={() => {
                  console.warn('[DetectionCanvas] Stream frame interrupted or reconnecting...');
                  setStreamError(true);
                  if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
                  retryTimeoutRef.current = setTimeout(() => {
                    setStreamCacheBuster(Date.now());
                  }, 1200);
                }}
              />
            ) : hasActiveVideo ? (
              /* Local MP4 video preview before backend session starts */
              <video
                ref={videoRef}
                src={customVideoUrl}
                className="absolute inset-0 z-0 h-full w-full pointer-events-none rounded bg-black object-contain"
                loop
                muted
                playsInline
                onLoadedMetadata={(e) => {
                  const tgt = e.target as HTMLVideoElement;
                  if (tgt.videoWidth && tgt.videoHeight) {
                    setVideoAspect(tgt.videoWidth / tgt.videoHeight);
                  }
                  setIsFirstFrameLoaded(true);
                }}
              />
            ) : null}

            <canvas ref={canvasRef} className="absolute inset-0 z-10 h-full w-full pointer-events-none rounded" />

            {/* AI Bounding Boxes: Shown in INFERENCE mode or always for video upload / camera recording */}
            {!isOverlayShowing && (isRunning || hasInferenceResult) && (feedMode === 'inference' || !isCameraSource || hasCameraRecording) && detections.length > 0 && (
              <BoundingBoxOverlay
                detections={detections}
                selectedDetectionId={selectedDetectionId}
                onSelectDetection={onSelectDetection}
                showAllBoxes={showAllBoxes}
                isHandPresent={isHandPresent}
                isSceneAnomaly={isSceneAnomaly}
              />
            )}
          </div>
        </div>
      )}

      <LoadingOverlay
        isStarting={isStarting}
        isCameraSource={isCameraSource}
        isVideoSource={isVideoSource}
        hasCameraRecording={hasCameraRecording}
        cameraStartingState={cameraStartingState}
        hasActiveVideo={hasActiveVideo}
        isRunning={isRunning}
        isFirstFrameLoaded={isFirstFrameLoaded}
        isCameraConnected={isCameraConnected}
      />

      {!isOverlayShowing && (
        <TopToolbar
          isRunning={isRunning}
          hasActiveVideo={hasActiveVideo}
          feedMode={feedMode}
          onFeedModeChange={onFeedModeChange}
          showAllBoxes={showAllBoxes}
          onToggleShowAllBoxes={() => setShowAllBoxes(!showAllBoxes)}
          isFullscreen={isFullscreen}
          onToggleFullscreen={toggleFullscreen}
          showHUD={showHUD}
          onToggleHUD={() => setShowHUD(!showHUD)}
          backendStatus={backendStats?.status}
          isCameraSource={isCameraSource}
          isVideoSource={isVideoSource}
          hasCameraRecording={hasCameraRecording}
          anomalyStatus={anomalyStatus}
          isStreaming={isStreaming}
          isFirstFrameLoaded={isFirstFrameLoaded}
          framesProcessed={effectiveFramesProcessed}
        />
      )}

      {/* Top-Right Status Pill + 3-Dot Source Menu */}
      {!isOverlayShowing && (
        <CanvasSourceMenu
          isCameraSource={isCameraSource}
          isCameraConnected={isCameraConnected}
          isStreaming={isStreaming}
          resolution={cameraConfig?.resolution || '1920x1080'}
          isFullscreen={isFullscreen}
          hasActiveVideo={hasActiveVideo}
          isRunning={isRunning}
          onToggleFullscreen={toggleFullscreen}
          onSwitchToOfflineVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onSwitchToLiveCamera={() => onRequestSwitchMode?.('oak-camera')}
          onConnectCamera={onOpenCameraSettings}
          onDisconnectCamera={onDisconnectCamera}
          onOpenCameraSettings={onOpenCameraSettings}
          onClearVideo={onClearCustomVideo}
        />
      )}

      {/* Left-Side Vertical Toolbar:
          - Camera mode: single Stream toggle + Record + Inference + Training
          - Offline Video mode: Inference + Training only */}
      {!isOverlayShowing && (
        <CameraLeftToolbar
          variant={isCameraSource && isCameraConnected && !hasCameraRecording ? 'camera' : 'video'}
          appMode={appMode}
          onModeChange={onModeChange}
          isStreaming={isStreaming}
          isRecording={isRecording}
          isSavingRecording={isSavingRecording}
          recordingDuration={recordingDuration}
          isRunning={isRunning}
          isStartingInference={isStarting}
          onToggleStream={onToggleStream}
          onStartStream={onStartStream}
          onStopStream={onStopStream}
          onToggleRecording={onToggleRecording}
          onStartInference={onToggleRunning}
          onStopInference={onStopInference || onToggleRunning}
          recordTooltip="Record Camera Stream"
        />
      )}

      {/* Recording Status Badge (rounded-xl theme card matching TopToolbar, no oval) */}
      {!isOverlayShowing && isRecording && (
        <div className="absolute top-2.5 sm:top-3 left-1/2 -translate-x-1/2 z-30 flex items-center h-7 sm:h-8 px-3 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border border-[var(--status-bad-border)] shadow-xs pointer-events-none select-none">
          <div className="flex items-center gap-2 text-[var(--status-bad-text)] font-bold text-xs tracking-wide">
            <span className="w-2 h-2 rounded-full bg-[var(--status-bad)] animate-pulse shrink-0" />
            <span>RECORDING</span>
            <span className="font-mono text-[var(--text-primary)] tabular-nums">
              {`${Math.floor(recordingDuration / 60).toString().padStart(2, '0')}:${(recordingDuration % 60).toString().padStart(2, '0')}`}
            </span>
          </div>
        </div>
      )}

      {!isOverlayShowing && canvasVerdict && (!isCameraSource || hasCameraRecording || isRunning) && (
        <CanvasVerdictOverlay
          data={canvasVerdict}
          onClose={() => setCanvasVerdict(null)}
        />
      )}

      {/* Floating Bottom Status Bar */}
      {/* {!isOverlayShowing && (isRunning || hasInferenceResult || isStreaming) && (
        <StatusBar fps={fps} />
      )} */}


    </div>
  );
};
