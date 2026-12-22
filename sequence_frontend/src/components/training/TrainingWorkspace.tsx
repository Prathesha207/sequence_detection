import React, { useEffect, useRef, useState } from 'react';
import type { StreamSourceType, CameraConfig } from '../../types';
import { useTrainingStore } from '../../store/trainingStore';
import { VideoUploadCard } from '../canvas/VideoUploadCard';
import { CameraOfflineCard } from '../canvas/CameraOfflineCard';
import { CameraStandbyCard } from '../canvas/CameraStandbyCard';
import { CameraLeftToolbar } from '../canvas/CameraLeftToolbar';
import { CanvasSourceMenu } from '../canvas/CanvasSourceMenu';
import { TrainingVideoCard } from './TrainingVideoCard';
import { TrainingDetailsCard } from './TrainingDetailsCard';
import { TrainingTelemetryView, formatTrainingError } from './TrainingTelemetryView';
import { getApiBaseUrl } from '../../lib/api';

interface TrainingWorkspaceProps {
  sourceType: StreamSourceType;
  isCameraConnected?: boolean;
  isStreaming?: boolean;
  cameraError?: string | null;
  cameraConfig?: CameraConfig;
  isRecording?: boolean;
  isSavingRecording?: boolean;
  recordingDuration?: number;
  onToggleRecording?: () => void;
  onStartStream?: () => void;
  onStopStream?: () => void;
  onRetryConnection?: () => void;
  onRequestSwitchMode?: (type: StreamSourceType) => void;
  onDeployToInference?: (modelName: string) => void;
  onShowToast?: (type: 'success' | 'error' | 'info' | 'warning', message: string) => void;
  onModeChange?: (mode: 'inference' | 'training') => void;
  onStartInference?: () => void;
  onToggleStream?: () => void;
  onOpenCameraSettings?: () => void;
  onDisconnectCamera?: () => void;
}

const formatDuration = (seconds: number): string => {
  if (!Number.isFinite(seconds) || seconds <= 0) return '00:00';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
};

const formatFileSize = (bytes: number): string => {
  if (!bytes || bytes <= 0) return '0 MB';
  const mb = bytes / (1024 * 1024);
  if (mb < 1) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${mb.toFixed(1)} MB`;
};

export const TrainingWorkspace: React.FC<TrainingWorkspaceProps> = ({
  sourceType,
  isCameraConnected = false,
  isStreaming = false,
  cameraError,
  cameraConfig,
  isRecording = false,
  isSavingRecording = false,
  recordingDuration = 0,
  onToggleRecording,
  onStartStream,
  onStopStream,
  onRetryConnection,
  onRequestSwitchMode,
  onDeployToInference,
  onShowToast,
  onModeChange,
  onStartInference,
  onToggleStream,
  onOpenCameraSettings,
  onDisconnectCamera,
}) => {
  const {
    job,
    detectionSetup,
    hyperparams,
    setHyperparams,
    setRoi,
    startTraining,
    stopTraining,
    isStarting,
    isStopping,
    fetchStatus,
    fetchHistory,
    fetchTrainingConfig,
    saveOutputFolder,
    defaultOutputDir,
    savedOutputDir,
    deployModel,
    resetJob,
    selectedDatasetVideo,
    selectedDatasetVideoName,
    videoMetadata,
    setSelectedDatasetVideo,
    setVideoMetadata,
  } = useTrainingStore();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [streamCacheBuster, setStreamCacheBuster] = useState<number>(Date.now());
  const retryTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastToastedFailKeyRef = useRef<string | null>(null);

  useEffect(() => {
    if (isStreaming) {
      setStreamCacheBuster(Date.now());
    }
  }, [isStreaming]);

  useEffect(() => {
    return () => {
      if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
    };
  }, []);

  useEffect(() => {
    fetchStatus();
    fetchHistory();
    fetchTrainingConfig();
  }, [fetchStatus, fetchHistory, fetchTrainingConfig]);

  useEffect(() => {
    if (job.status === 'failed') {
      const failKey = `${job.job_id || ''}:${job.error || job.stage_detail || ''}`;
      if (lastToastedFailKeyRef.current !== failKey) {
        lastToastedFailKeyRef.current = failKey;
        onShowToast?.('error', formatTrainingError(job.error || job.stage_detail));
      }
    } else if (job.status === 'preparing' || job.status === 'training' || job.status === 'idle') {
      lastToastedFailKeyRef.current = null;
    }
  }, [job.status, job.job_id, job.error, job.stage_detail, onShowToast]);

  useEffect(() => {
    if (job.status === 'completed' || job.status === 'failed' || job.status === 'stopped') {
      fetchHistory();
      if (job.status === 'completed') {
        fetchTrainingConfig();
      }
      return;
    }
    if (isStopping || (job.status !== 'training' && job.status !== 'preparing' && job.status !== 'evaluating')) {
      return;
    }
    const interval = setInterval(() => {
      fetchStatus();
    }, 1000);
    return () => clearInterval(interval);
  }, [job.status, isStopping, fetchStatus, fetchHistory, fetchTrainingConfig]);

  const handleVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const url = URL.createObjectURL(file);
      setSelectedDatasetVideo(url, file.name, null, file);
      setVideoMetadata({
        durationSeconds: 0,
        durationFormatted: '--:--',
        width: 0,
        height: 0,
        sizeBytes: file.size,
        sizeFormatted: formatFileSize(file.size),
      });
      onShowToast?.('success', `Selected training clip: ${file.name}`);
    }
    e.target.value = '';
  };

  const handleVideoMetadataLoaded = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const videoEl = e.currentTarget;
    setVideoMetadata({
      durationSeconds: videoEl.duration || 0,
      durationFormatted: formatDuration(videoEl.duration || 0),
      width: videoEl.videoWidth || 0,
      height: videoEl.videoHeight || 0,
      sizeBytes: videoMetadata?.sizeBytes || 0,
      sizeFormatted: videoMetadata?.sizeFormatted || '-- MB',
    });
  };

  const handleStartFromCard = async () => {
    if (!hyperparams.model_name.trim()) {
      onShowToast?.('warning', 'Please enter a Training Name');
      return;
    }
    if (!hyperparams.prompt.trim()) {
      onShowToast?.('warning', 'Please enter a Training Prompt');
      return;
    }
    const ok = await startTraining();
    if (ok) {
      onShowToast?.('success', `Started training for '${hyperparams.model_name.trim()}'`);
    } else {
      const errMsg = useTrainingStore.getState().lastError;
      onShowToast?.('error', errMsg || 'Failed to start training pipeline');
    }
  };

  const handleDeploy = async () => {
    if (!job.job_id) return;
    const res = await deployModel(job.job_id);
    if (res.success) {
      onShowToast?.('success', `Deployed '${job.model_name}' as active SOP model!`);
      onDeployToInference?.(job.model_name);
    } else {
      onShowToast?.('error', res.message);
    }
  };

  const isRunning =
    job.status === 'training' || job.status === 'preparing' || job.status === 'evaluating';
  const showTrainingTelemetry =
    isRunning || job.status === 'completed' || job.status === 'failed';

  if (showTrainingTelemetry) {
    return (
      <TrainingTelemetryView
        job={job}
        fallbackModelName={hyperparams.model_name}
        isRunning={isRunning}
        isStopping={isStopping}
        onStop={async () => {
          const stopped = await stopTraining();
          if (stopped) {
            onShowToast?.('info', 'Training stopped.');
          }
        }}
        onReset={() => resetJob()}
        onNewTraining={() => {
          setSelectedDatasetVideo(null, null);
          setHyperparams({ model_name: '', prompt: '', roi: null });
          resetJob();
        }}
        onDeploy={handleDeploy}
      />
    );
  }

  const isVideoSource = sourceType === 'uploaded-video';
  const isCameraSource = sourceType === 'oak-camera' || sourceType === 'webcam';
  const showCardBg =
    isVideoSource ||
    Boolean(selectedDatasetVideo) ||
    (isCameraSource && (!isCameraConnected || !isStreaming));

  return (
    <div
      className="relative w-full flex-1 h-full min-h-[350px] lg:min-h-0 overflow-hidden border border-[var(--border-color)] shadow-sm select-none group rounded-3xl transition-colors duration-200"
      style={{ backgroundColor: showCardBg ? 'var(--bg-card)' : '#000000' }}
    >
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleVideoUpload}
        accept="video/*"
        className="hidden"
      />

      {/* Video Mode Step 1: Upload Card */}
      {isVideoSource && !selectedDatasetVideo && (
        <VideoUploadCard
          uploadProgress={null}
          isSelectingVideo={false}
          title="Upload Video for Training"
          subtitle={
            <>
              Click here to upload a training video, optionally draw an ROI, then enter your{' '}
              <span className="font-bold text-[var(--accent-main)]">Training Name &amp; Prompt</span>.
            </>
          }
          onCardClick={() => fileInputRef.current?.click()}
        />
      )}

      {/* Selected Video (Uploaded OR Recorded from OAK Camera) + Training Details */}
      {selectedDatasetVideo && (
        <div className="absolute inset-0 w-full h-full p-4 sm:p-5 z-10 overflow-y-auto custom-scrollbar flex flex-col rounded-3xl bg-[var(--bg-card)]">
          <div className="flex flex-col lg:flex-row gap-4 sm:gap-5 w-full flex-1 min-h-0 items-stretch">
            <TrainingVideoCard
              videoUrl={selectedDatasetVideo}
              videoName={selectedDatasetVideoName}
              metadata={videoMetadata}
              roi={hyperparams.roi}
              onChangeRoi={setRoi}
              onRoiInvalid={(msg) => onShowToast?.('warning', msg)}
              onMetadataLoaded={handleVideoMetadataLoaded}
              replaceLabel={isCameraSource ? 'Re-record Video' : 'Replace Video'}
              onReplaceVideo={() => {
                if (isCameraSource) {
                  setSelectedDatasetVideo(null, null);
                  onStartStream?.();
                } else {
                  fileInputRef.current?.click();
                }
              }}
            />

            <TrainingDetailsCard
              modelName={hyperparams.model_name}
              prompt={hyperparams.prompt}
              outputDir={hyperparams.output_dir}
              savedOutputDir={savedOutputDir}
              defaultOutputDir={defaultOutputDir}
              roi={hyperparams.roi}
              detectionSetup={detectionSetup}
              isStarting={isStarting}
              onChangeModelName={(val) => setHyperparams({ model_name: val })}
              onChangePrompt={(val) => setHyperparams({ prompt: val })}
              onChangeOutputDir={(val) => setHyperparams({ output_dir: val })}
              onSaveOutputDir={async (val) => {
                const res = await saveOutputFolder(val);
                if (res.ok) {
                  onShowToast?.('success', `Saved workspace folder: ${res.workspace_dir}`);
                } else {
                  onShowToast?.('error', res.error || 'Failed to save output folder');
                }
              }}
              onClearRoi={() => setRoi(null)}
              onStartTraining={handleStartFromCard}
              onClearVideo={() => {
                setSelectedDatasetVideo(null, null);
                onShowToast?.('info', 'Training video cleared');
              }}
            />
          </div>
        </div>
      )}

      {/* Camera Mode Cards (shown when no recorded video is open) */}
      {isCameraSource && !selectedDatasetVideo && !isCameraConnected && (
        <CameraOfflineCard
          onSwitchToVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onRetryConnection={onRetryConnection}
          onCanvasClick={() => { }}
          errorMessage={cameraError}
        />
      )}

      {isCameraSource && !selectedDatasetVideo && isCameraConnected && !isStreaming && (
        <CameraStandbyCard
          mode="training"
          onStartStream={onStartStream}
          onSwitchToVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onUploadTrainingVideo={() => fileInputRef.current?.click()}
          onCanvasClick={() => { }}
        />
      )}

      {isCameraSource && !selectedDatasetVideo && isCameraConnected && isStreaming && (
        <div className="relative w-full h-full flex items-center justify-center bg-black">
          <img
            src={`${getApiBaseUrl()}/oak/inference/stream/live?t=${streamCacheBuster}`}
            className="w-full h-full object-contain"
            alt="OAK Camera Training Feed"
            onError={() => {
              if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
              retryTimeoutRef.current = setTimeout(() => {
                setStreamCacheBuster(Date.now());
              }, 1200);
            }}
          />

          <div
            className={`absolute z-30 flex items-center h-8 px-3 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border shadow-xs select-none ${
              isRecording
                ? 'top-5 sm:top-6 left-1/2 -translate-x-1/2 border-[var(--status-bad-border)]'
                : 'top-5 sm:top-6 left-5 sm:left-6 border-[var(--border-color)]'
            }`}
          >
            {isRecording ? (
              <div className="flex items-center gap-2 text-[var(--status-bad-text)] font-bold text-xs tracking-wide">
                <span className="w-2 h-2 rounded-full bg-[var(--status-bad)] animate-pulse shrink-0" />
                <span>RECORDING</span>
                <span className="font-mono text-[var(--text-primary)] tabular-nums">
                  {formatDuration(recordingDuration)}
                </span>
              </div>
            ) : (
              <div className="flex items-center gap-1.5 text-[var(--accent-main)] font-bold text-xs">
                <span className="w-2 h-2 rounded-full bg-[var(--accent-main)] animate-pulse shrink-0" />
                <span>LIVE STREAM</span>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Top-Right Status Pill + 3-Dot Source Menu */}
      {!selectedDatasetVideo && (
        <CanvasSourceMenu
          isCameraSource={isCameraSource}
          isCameraConnected={isCameraConnected}
          isStreaming={isStreaming}
          resolution={cameraConfig?.resolution || '1920x1080'}
          hasActiveVideo={Boolean(selectedDatasetVideo)}
          onSwitchToOfflineVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onSwitchToLiveCamera={() => onRequestSwitchMode?.('oak-camera')}
          onConnectCamera={onOpenCameraSettings}
          onDisconnectCamera={onDisconnectCamera}
          onOpenCameraSettings={onOpenCameraSettings}
        />
      )}

      {/* Left-Side Vertical Toolbar (Training mode) */}
      {!selectedDatasetVideo && (
        <CameraLeftToolbar
          variant={isCameraSource && isCameraConnected ? 'camera' : 'video'}
          appMode="training"
          onModeChange={onModeChange}
          isStreaming={isStreaming}
          isRecording={isRecording}
          isSavingRecording={isSavingRecording}
          recordingDuration={recordingDuration}
          onToggleStream={onToggleStream}
          onStartStream={onStartStream}
          onStopStream={onStopStream}
          onToggleRecording={onToggleRecording}
          onStartInference={onStartInference}
          recordTooltip="Record Training Video"
        />
      )}
    </div>
  );
};
