import React, { useState, useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import type { ThemeMode, StreamSourceType } from './types';
import { LandingScreen } from './components/LandingScreen';
import { lockScroll, unlockScroll } from './utils/scrollLock';
import { Header } from './components/Header';
import { DetectionCanvas } from './components/DetectionCanvas';
import { SequenceSidebar } from './components/sequence/SequenceSidebar';
import { CameraSettingsModal } from './components/CameraSettingsModal';
import { HelpModal } from './components/HelpModal';
import { Modal, Toast, Button } from './components/ui';
import { useInferenceStore } from './store/inferenceStore';

import { AlertTriangle } from 'lucide-react';
import { getApiBaseUrl } from './lib/api';
import { cameraService } from './components/service/cameraService';
import { resetBBoxCache, mapDetections } from './utils/mlDataMapper';
import { DEFAULT_VIDEO_WIDTH, DEFAULT_VIDEO_HEIGHT } from './utils/constants';
import { loadSessionState, saveSessionState, clearSessionState, clearVideoSessionState } from './utils/sessionPersistence';
import { selectAndLoadModel, loadModelSteps } from './utils/modelService';
import { useTrainingStore } from './store/trainingStore';
import { TrainingWorkspace } from './components/training/TrainingWorkspace';
import { TrainingSidebar } from './components/training/TrainingSidebar';

// Extracted hooks — each one owns a clean slice of state + effects
import { useBackendHealth } from './hooks/useBackendHealth';
import { useToastAndLogs } from './hooks/useToastAndLogs';
import { useCameraStatus } from './hooks/useCameraStatus';
import { useRecording } from './components/hooks/useRecording';
import { useVideoPipeline } from './hooks/useVideoPipeline';
import { useInferenceLoop } from './hooks/useInferenceLoop';
import { useAnomalyStatus } from './hooks/useAnomalyStatus';

export default function App() {
  // ─── 1. System Health ──────────────────────────────────────────────
  const { systemInitialized, setSystemInitialized, isBackendConnected, handleInitializeSystem } = useBackendHealth();

  // ─── 2. Toast Notifications & Activity Logs ────────────────────────
  const { toast, setToast, showToast, logs, addLog } = useToastAndLogs();

  // ─── Training Pipeline Studio State ────────────────────────────────
  const {
    appMode,
    setAppMode,
    job: trainingJob,
    startTraining,
    stopTraining,
    isStarting: isTrainingStarting,
    selectedDatasetVideo,
    setSelectedDatasetVideo,
    hyperparams: trainingHyperparams,
  } = useTrainingStore();

  const isTrainingRunning =
    trainingJob.status === 'training' ||
    trainingJob.status === 'preparing' ||
    trainingJob.status === 'evaluating';

  // ─── 3. Theme & UI Shell ───────────────────────────────────────────
  const [theme, setTheme] = useState<ThemeMode>(() => {
    if (typeof window !== 'undefined') {
      const saved = localStorage.getItem('sequencedetection-theme') as ThemeMode | null;
      if (saved && (saved === 'pond-light' || saved === 'pond-dark' || saved === 'nature')) {
        return saved;
      }
    }
    return 'pond-light';
  });

  const handleThemeChange = (newTheme: ThemeMode) => {
    if (typeof document !== 'undefined') {
      document.documentElement.setAttribute('data-theme', newTheme);
      document.body.setAttribute('data-theme', newTheme);
      const themeClass = newTheme === 'pond-dark' ? 'theme-pond-dark dark' : newTheme === 'nature' ? 'theme-nature dark' : 'theme-pond-light';
      document.documentElement.className = themeClass;
      document.body.className = themeClass;
      try { localStorage.setItem('sequencedetection-theme', newTheme); } catch { }
    }
    setTheme(newTheme);
  };

  const [feedMode, setFeedMode] = useState<'raw' | 'inference'>('inference');
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [helpOpen, setHelpOpen] = useState<boolean>(false);
  const [selectedDetectionId, setSelectedDetectionId] = useState<string | null>(null);

  // ─── 4. Source Mode Coordination ───────────────────────────────────
  // Seed sourceType from session so refresh preserves the active source
  const [sourceType, setSourceType] = useState<StreamSourceType>(() => {
    const s = loadSessionState();
    return (s?.sourceType as StreamSourceType) ?? 'uploaded-video';
  });
  const [pendingSourceSwitch, setPendingSourceSwitch] = useState<StreamSourceType | null>(null);
  const manualOfflineRef = useRef<boolean>(false);

  // ─── 5. Camera Hardware ────────────────────────────────────────────
  const camera = useCameraStatus(addLog, showToast);

  // ─── Shared Pipeline State ─────────────────────────────────────────
  const initialSession = useMemo(() => loadSessionState(), []);
  // Seed isRunning and all metrics from session so Ctrl+R keeps stats and detections visible
  const [isRunning, setIsRunning] = useState<boolean>(() => {
    return (initialSession as any)?.isRunning ?? false;
  });
  const [isStarting, setIsStarting] = useState<boolean>(false);
  const [fps, setFps] = useState<number>(() => {
    if (initialSession?.sourceType === 'oak-camera' || initialSession?.sourceType === 'webcam') return 0;
    return (initialSession as any)?.fps ?? 0;
  });
  const [framesProcessed, setFramesProcessed] = useState<number>(() => {
    if (initialSession?.sourceType === 'oak-camera' || initialSession?.sourceType === 'webcam') return 0;
    return (initialSession as any)?.framesProcessed ?? 0;
  });
  const [uptimeSeconds, setUptimeSeconds] = useState<number>(() => {
    if (initialSession?.sourceType === 'oak-camera' || initialSession?.sourceType === 'webcam') return 0;
    return (initialSession as any)?.uptimeSeconds ?? 0;
  });
  const [detections, setDetections] = useState<import('./types').DetectionBox[]>(() => {
    if (initialSession?.sourceType === 'oak-camera' || initialSession?.sourceType === 'webcam') return [];
    return (initialSession as any)?.detections ?? [];
  });
  const [lastCameraFrame, setLastCameraFrame] = useState<string | undefined>(() => (initialSession as any)?.lastCameraFrame);
  const [lastVideoFrame, setLastVideoFrame] = useState<string | undefined>(() => (initialSession as any)?.lastVideoFrame);

  const activeModel = useInferenceStore(state => state.activeModel);

  // Restore activeModel and inference store stats from session on mount
  useEffect(() => {
    const savedModel = initialSession?.activeModel;
    if (savedModel && !useInferenceStore.getState().activeModel) {
      useInferenceStore.getState().setActiveModel(savedModel);
      loadModelSteps(savedModel).catch(() => {});
    }
    const stats = (initialSession as any)?.stats;
    if (stats && stats.status !== 'idle' && (stats.model || stats.active_model)) {
      if (initialSession?.sourceType !== 'oak-camera' && initialSession?.sourceType !== 'webcam') {
        useInferenceStore.getState().replaceStats(stats);
      }
    }
  }, [initialSession]);

  // Maintain fresh refs for session state snapshots
  const detectionsRef = useRef(detections);
  detectionsRef.current = detections;
  const framesProcessedRef = useRef(framesProcessed);
  framesProcessedRef.current = framesProcessed;
  const fpsRef = useRef(fps);
  fpsRef.current = fps;
  const uptimeSecondsRef = useRef(uptimeSeconds);
  uptimeSecondsRef.current = uptimeSeconds;
  const sourceTypeRef = useRef(sourceType);
  sourceTypeRef.current = sourceType;

  // Keep sessionStorage in sync with active inference source, running state, and model
  useEffect(() => {
    saveSessionState({
      sourceType,
      isRunning,
      activeModel,
    });
  }, [sourceType, isRunning, activeModel]);

  useEffect(() => {
    void useTrainingStore.getState().fetchTrainingConfig();
  }, []);

  // Snapshot cache to preserve complete run state across source toggling
  interface SourceStateSnapshot {
    detections: import('./types').DetectionBox[];
    stats: import('./store/inferenceStore').InferenceStats;
    framesProcessed: number;
    fps: number;
    uptimeSeconds: number;
    selectedDetectionId: string | null;
    videoDimensions: { width: number; height: number } | null;
    lastCameraFrame?: string;
    lastVideoFrame?: string;
  }

  const sourceStateCache = React.useRef<{
    video: SourceStateSnapshot | null;
    camera: SourceStateSnapshot | null;
  }>({
    video: null,
    camera: null,
  });

  // ─── 6. Derived Source States ──────────────────────────────────────
  const backendStats = useInferenceStore(state => state.stats);
  const isVideoSource = sourceType === 'uploaded-video';
  const isCameraSource = sourceType === 'oak-camera' || sourceType === 'webcam';

  const pendingVideoResetRef = useRef<Promise<void> | null>(null);
  const resetVideoBackendSession = (sid: string | null) => {
    if (!sid) return;
    const req = fetch(`${getApiBaseUrl()}/video/reset/${sid}`, { method: 'POST' })
      .then(() => undefined)
      .catch(() => undefined)
      .finally(() => {
        if (pendingVideoResetRef.current === req) {
          pendingVideoResetRef.current = null;
        }
      });
    pendingVideoResetRef.current = req;
  };

  // ─── 7. Video Pipeline ─────────────────────────────────────────────
  const video = useVideoPipeline({
    showToast,
    addLog,
    sourceType,
    isRunning,
    setIsRunning,
    setDetections,
    setFramesProcessed,
    setFps,
    setCameraStartingState: camera.setCameraStartingState,
    setSourceType,
    setIsStarting,
    setLastVideoFrame,
    pendingBackendResetRef: pendingVideoResetRef,
  });

  const hasActiveVideo = isVideoSource && Boolean(video.customVideoUrl || video.customVideoName);

  // ─── 8. Camera Pipeline (startCameraPipeline / stopCameraPipeline) ─
  const startCameraPipeline = async (): Promise<boolean> => {
    if (!camera.cameraConfig.id) {
      showToast('error', 'No camera configured in database. Please add and connect a camera first.');
      setSettingsOpen(true);
      return false;
    }
    setDetections([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    camera.setCameraStartingState('waking_camera');
    addLog('Step 1/3: Starting OAK Camera device (POST /oak/start)...', 'info');

    try {
      const startRes = await cameraService.start({
        camera_id: camera.cameraConfig.id,
        ip_address: camera.cameraConfig.ipAddress || undefined,
      });
      if (startRes?.status === 'error') throw new Error(startRes.message || 'Camera start failed');
      if (startRes?.camera_settings) {
        camera.applyBackendCameraSettings(startRes.camera_settings, startRes.camera_id);
      } else {
        await camera.refreshCameraConfig(true);
      }

      const streamRes = await cameraService.startStream();
      if (streamRes?.status === 'error') throw new Error(streamRes.message || 'Stream start failed');
      camera.setIsStreaming(true);

      const activeM = useInferenceStore.getState().activeModel;
      if (activeM) {
        await loadModelSteps(activeM);
      }

      useInferenceStore.getState().clearSequenceHistory();
      const saveCam = useTrainingStore.getState().saveCameraInference;
      const inferenceRes = await cameraService.startLiveInference('live', activeM || undefined, {
        save_results: saveCam,
        continuous: true,
      });
      if (inferenceRes?.status === 'error') throw new Error(inferenceRes.message || 'Inference start failed');

      camera.setCameraStartingState('waiting_frame');
      addLog('Step 2/3: Stream started • Waiting for camera sensor to warm up...', 'info');

      await new Promise((resolve) => setTimeout(resolve, 1500));

      camera.setCameraStartingState('ready');
      setIsRunning(true);
      showToast('success', 'Camera inference started successfully');
      addLog('Step 3/3: First live frame received (1080p). Starting inference • YOLOv8 active.', 'success');
      return true;
    } catch (error) {
      console.error('Failed to start camera pipeline:', error);
      camera.setCameraStartingState('ready');
      setIsRunning(false);
      showToast('error', 'Failed to start camera device');
      addLog('Error: Failed to connect to OAK stream or live inference.', 'error');
      return false;
    }
  };

  const stopCameraPipeline = async () => {
    camera.setCameraStartingState('ready');
    setIsRunning(false);
    setDetections([]);
    try {
      await cameraService.stopStream();
      camera.setIsStreaming(false);
    } catch (err) {
      console.warn('Stream stop call failed:', err);
    }
  };

  // ─── 9. Inference Loop (owns transport and sets states) ────────────
  const inference = useInferenceLoop({
    sourceType,
    videoSessionId: video.videoSessionId,
    cameraRecordSessionId: video.cameraRecordSessionId,
    showToast,
    addLog,
    startCameraPipeline,
    setDetections,
    setVideoDimensions: video.setVideoDimensions,
    cameraService,
    setCameraIsStreaming: camera.setIsStreaming,
    isRunning,
    setIsRunning,
    isStarting,
    setIsStarting,
    fps,
    setFps,
    framesProcessed,
    setFramesProcessed,
    uptimeSeconds,
    setUptimeSeconds,
    setLastCameraFrame,
  });

  // Recalculate derived values that depend on inference state.
  // NOTE: isRunning=true means inference is active regardless of stream state flags —
  // this handles the post-refresh window where isRunning is seeded true but camera/video
  // flags haven't fully settled yet.
  const hasActiveStream = isRunning || (isVideoSource && hasActiveVideo) || (isCameraSource && camera.isCameraDeviceActive && camera.cameraStartingState === 'ready');
  const isStandby = !hasActiveStream && !isRunning && detections.length === 0;

  // ─── Auto-resume after page refresh ───────────────────────────────
  // On mount: isRunning, videoSessionId, and sourceType are already seeded
  // from sessionStorage. useInferenceLoop will automatically start polling
  // because its effect depends on [isRunning, videoSessionId, sourceType] —
  // all of which are already set correctly on mount.
  //
  // This effect only handles side-effects the polling loop can't do itself:
  //   • Log the reconnect message
  //   • Restore camera.isStreaming for camera sources
  //   • Stop isRunning ONLY if the video session is definitively gone (404)
  const didAutoResume = useRef(false);
  useEffect(() => {
    if (didAutoResume.current) return;
    didAutoResume.current = true;
    // Sync training job status on mount regardless of which view mode is open
    void useTrainingStore.getState().fetchStatus();

    const saved = loadSessionState();
    const st = ((saved?.sourceType || sourceType) as StreamSourceType);
    const isVideo = st === 'uploaded-video';
    const isCamera = st === 'oak-camera' || st === 'webcam';
    const savedIsRunning = Boolean(saved?.isRunning);
    const resumeVideoSid = isVideo ? saved?.videoSessionId : saved?.cameraRecordSessionId;

    if (resumeVideoSid) {
      fetch(`${getApiBaseUrl()}/video/status/${resumeVideoSid}`, { method: 'GET', cache: 'no-store' })
        .then(async (res) => {
          if (res.status === 404) {
            if (isVideo) {
              clearVideoSessionState();
            } else {
              saveSessionState({ cameraRecordSessionId: null, cameraRecordUrl: undefined, cameraRecordName: undefined, isRunning: false });
            }
            setIsRunning(false);
            if (savedIsRunning) {
              addLog('Video session no longer exists on backend — inference stopped.', 'info');
            }
            return;
          }
          if (!res.ok) return;
          const data = await res.json();
          if (!data) return;

          // Sync backend authoritative stats and detections
          const resolvedModel = data.model;
          if (resolvedModel && !useInferenceStore.getState().activeModel) {
            useInferenceStore.getState().setActiveModel(resolvedModel);
            loadModelSteps(resolvedModel).catch(() => {});
          }
          useInferenceStore.getState().setStats(data);
          if (data.fps) setFps(data.fps);
          const frameCount = typeof data.frame === 'number' ? data.frame : 0;
          if (frameCount > 0) {
            setFramesProcessed(frameCount);
            setUptimeSeconds(Math.floor(frameCount / (data.fps || 30)));
          }
          if (data.video_width && data.video_height) {
            video.setVideoDimensions({ width: data.video_width, height: data.video_height });
          }

          const vw = data.video_width || DEFAULT_VIDEO_WIDTH;
          const vh = data.video_height || DEFAULT_VIDEO_HEIGHT;
          const incomingDetections = mapDetections(data, vw, vh);
          if (incomingDetections.length > 0) {
            setDetections(incomingDetections);
          }

          const activeMlStates = new Set([
            'processing', 'queued', 'INSPECTING', 'STEP IN PROGRESS', 'OUT OF ORDER', 'PAUSED',
          ]);
          const backendIsRunning =
            data.session_status === 'processing' ||
            (activeMlStates.has(String(data.status || '')) && !data.final);

          if (backendIsRunning) {
            setIsRunning(true);
            addLog('🔄 Page refreshed — reconnecting to active video inference session...', 'info');
          } else {
            setIsRunning(false);
            if (savedIsRunning) {
              addLog('Video inference was already stopped on the backend.', 'info');
            } else if (incomingDetections.length > 0 || frameCount > 0) {
              addLog('🔄 Page refreshed — restored inference stats and detections.', 'info');
            }
          }
        })
        .catch(() => {
          // Network error — leave state as restored from sessionStorage
        });
    } else if (isCamera) {
      fetch(`${getApiBaseUrl()}/oak/health`, { method: 'GET', cache: 'no-store' })
        .then(async (res) => {
          if (!res.ok) return;
          const health = await res.json();
          const backendStreaming = Boolean(health?.streaming);
          const backendInferring = Boolean(health?.inference_thread);
          if (backendStreaming || backendInferring) {
            camera.setIsStreaming(true);
            camera.setCameraStartingState('ready');
          }
          if (backendInferring) {
            const m = useInferenceStore.getState().activeModel || saved?.activeModel;
            if (m) {
              loadModelSteps(m).catch(() => {});
            }
            setIsRunning(true);
            addLog('🔄 Page refreshed — reconnecting to live camera inference stream...', 'info');
          } else if (savedIsRunning) {
            setIsRunning(false);
          }
        })
        .catch(() => {
          if (savedIsRunning) {
            camera.setIsStreaming(true);
          }
        });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ─── 10. Anomaly Detection (computed exactly once per render) ──────
  const anomalyFinal = useAnomalyStatus({
    hasActiveStream,
    isRunning,
    isStarting,
    isCameraSource,
    framesProcessed,
    backendStats,
    addLog,
    detections,
  });

  // ─── 10. Mode Switching ────────────────────────────────────────────
  const executeSwitchMode = async (targetType: StreamSourceType) => {
    const isCurrentCamera = sourceType === 'oak-camera' || sourceType === 'webcam';
    const isTargetCamera = targetType === 'oak-camera' || targetType === 'webcam';
    const currentKey = isCurrentCamera ? 'camera' : 'video';
    const targetKey = isTargetCamera ? 'camera' : 'video';

    // 1. Snapshot current source state before switching away
    sourceStateCache.current[currentKey] = {
      detections,
      stats: useInferenceStore.getState().stats,
      framesProcessed,
      fps,
      uptimeSeconds,
      selectedDetectionId,
      videoDimensions: video.videoDimensions,
      lastCameraFrame: isCurrentCamera ? lastCameraFrame : undefined,
      lastVideoFrame: !isCurrentCamera ? lastVideoFrame : undefined,
    };

    // 2. Stop running stream/inference on previous source
    if (isCurrentCamera) {
      if (isRunning) { setIsRunning(false); cameraService.stopLiveInference().catch(() => { }); }
      if (camera.isStreaming) { cameraService.stopStream().catch(() => { }); camera.setIsStreaming(false); }
    } else if (isRunning && video.videoSessionId) {
      setIsRunning(false);
      fetch(`${getApiBaseUrl()}/video/stop/${video.videoSessionId}`, { method: 'POST' }).catch(() => { });
    }

    // 3. Switch source
    setSourceType(targetType);
    setPendingSourceSwitch(null);
    setSelectedDetectionId(null);

    // 4. Force a clean slate for the target source (fixes bug where old galleries persist)
    sourceStateCache.current[targetKey] = null;
    setDetections([]);
    useInferenceStore.getState().resetStats();
    useInferenceStore.getState().setActiveModel('');
    resetBBoxCache();
    setFramesProcessed(0);
    setFps(0);
    setUptimeSeconds(0);
    setSelectedDetectionId(null);
    if (isTargetCamera) {
      setLastCameraFrame(undefined);
    } else {
      setLastVideoFrame(undefined);
    }

    if (isTargetCamera) {
      camera.setCameraStartingState('ready');
      camera.setIsStreaming(false);
      video.clearCameraRecording(); // CRITICAL: prevent old recordings from hijacking the camera UI and showing the video inference card
      if (isCurrentCamera !== isTargetCamera) {
        useTrainingStore.getState().setSelectedDatasetVideo(null, null);
      }
      addLog(`Stream source switched to: ${targetType.toUpperCase()}`, 'info');
      showToast('info', 'Switched to OAK Camera mode');
      // No auto-start — CameraStandbyCard renders until user clicks Start Stream.
    } else {
      camera.setCameraStartingState('ready');
      if (isCurrentCamera !== isTargetCamera) {
        useTrainingStore.getState().setSelectedDatasetVideo(null, null);
      }
      if (video.customVideoUrl) {
        showToast('info', 'Switched to Video mode • Press Start Inference to evaluate');
      } else {
        showToast('info', 'Switched to Video mode');
      }
      addLog(`Stream source switched to: ${targetType.toUpperCase()}`, 'info');
    }
  };

  const handleRequestSwitchMode = (targetType: StreamSourceType) => {
    if (targetType === sourceType) return;
    const isCurrentCamera = sourceType === 'oak-camera' || sourceType === 'webcam';
    const isTargetCamera = targetType === 'oak-camera' || targetType === 'webcam';
    if (inference.isRunning && isCurrentCamera !== isTargetCamera) {
      setPendingSourceSwitch(targetType);
      return;
    }
    executeSwitchMode(targetType);
  };

  const handleConfirmSwitchMode = () => {
    if (!pendingSourceSwitch) return;

    executeSwitchMode(pendingSourceSwitch);
  };

  // ─── 11. Metrics ──────────────────────────────────────────────────
  const metrics = useMemo(() => {
    const totalConf = anomalyFinal.activeDetections.reduce((acc, d) => acc + d.confidence, 0);
    const avgConfidence = anomalyFinal.activeDetections.length > 0 ? totalConf / anomalyFinal.activeDetections.length : 0;
    const speciesCounts: Record<string, number> = {};
    anomalyFinal.activeDetections.forEach((d) => { speciesCounts[d.species] = (speciesCounts[d.species] || 0) + 1; });
    return {
      fps: inference.fps,
      inferenceTimeMs: inference.fps > 0 ? 1000 / inference.fps : 0,
      framesProcessed: inference.framesProcessed,
      uptimeSeconds: inference.uptimeSeconds,
      avgConfidence,
      speciesCounts,
    };
  }, [anomalyFinal.activeDetections, inference.fps, inference.framesProcessed, inference.uptimeSeconds]);

  const recording = useRecording();
  const pendingRecordedTrainingClipRef = useRef<{
    rawUrl: string;
    filename: string;
    recordingPath: string | null;
    durationSeconds: number;
    durationFormatted: string;
    width: number;
    height: number;
    sizeBytes: number;
    sizeFormatted: string;
  } | null>(null);

  const handleToggleRecording = async () => {
    if (video.cameraRecordSessionId || isRunning) return;
    if (recording.isRecording) {
      const res = await recording.stopRecording();
      if (camera.isStreaming) {
        camera.setIsStreaming(false);
        try {
          await cameraService.stopStream();
        } catch { }
      }
      if (res && res.filename) {
        if (res.session_id) {
          const rawUrl = `${getApiBaseUrl()}/video/raw/${res.session_id}`;
          const durSec = res.duration || 0;
          const mins = Math.floor(durSec / 60);
          const secs = Math.floor(durSec % 60);
          const durFormatted =
            durSec > 0
              ? `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`
              : '--:--';
          const sizeBytes = res.file_size || 0;
          const sizeFormatted =
            sizeBytes > 0
              ? sizeBytes / (1024 * 1024) < 1
                ? `${Math.round(sizeBytes / 1024)} KB`
                : `${(sizeBytes / (1024 * 1024)).toFixed(1)} MB`
              : '-- MB';

          pendingRecordedTrainingClipRef.current = {
            rawUrl,
            filename: res.filename,
            recordingPath: res.recording_path || null,
            durationSeconds: durSec,
            durationFormatted: durFormatted,
            width: res.width || 0,
            height: res.height || 0,
            sizeBytes,
            sizeFormatted,
          };
        }
        showToast('success', `Recording saved: ${res.filename}`);
        addLog(`Camera recording saved: ${res.filename}`, 'success');
      }
    } else {
      pendingRecordedTrainingClipRef.current = null;
      if (!camera.isStreaming && camera.startCameraStream) {
        await camera.startCameraStream();
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
      const fmt = camera.effectiveCameraConfig.recordingFormat || 'MP4';
      await recording.startRecording(fmt);
    }
  };

  // ─── 12. Misc Handlers ────────────────────────────────────────────
  const handleRestart = () => {

    setSelectedDetectionId(null);
    addLog('Pipeline reset triggered. Reconnecting to camera stream...', 'info');
    inference.setFramesProcessed(0);
    inference.setUptimeSeconds(0);
    setTimeout(() => addLog('Camera re-connected • YOLOv8 model inference active', 'success'), 400);
  };

  const handleTakeSnapshot = () => {

    addLog(`Snapshot captured at ${new Date().toLocaleTimeString()} (Frame #${inference.framesProcessed})`, 'success');
    const heroEl = document.getElementById('detection-hero-viewport');
    if (heroEl) {
      heroEl.classList.add('ring-4', 'ring-white');
      setTimeout(() => heroEl.classList.remove('ring-4', 'ring-white'), 300);
    }
  };

  const uploadTriggerRef = React.useRef<(() => void) | null>(null);

  const resetVideoRunAndClearSession = () => {
    const prevSid = video.videoSessionId;
    setSelectedDetectionId(null);
    inference.setUptimeSeconds(0);
    sourceStateCache.current.video = null;
    video.handleClearVideo();
    resetVideoBackendSession(prevSid);
  };

  const handleResetVideo = () => {
    resetVideoRunAndClearSession();
    showToast('info', 'Video and all detection cards cleared');
    addLog('Video cleared • Detection cards and counts reset.', 'info');
  };

  const handleClearCustomVideo = handleResetVideo;

  const handleResetCamera = async () => {

    setSelectedDetectionId(null);
    setIsRunning(false);
    setDetections([]);
    useInferenceStore.getState().resetStats();
    useInferenceStore.getState().setActiveModel('');
    resetBBoxCache();
    inference.setFramesProcessed(0);
    inference.setFps(0);
    inference.setUptimeSeconds(0);
    sourceStateCache.current.camera = null;
    setLastCameraFrame(undefined);
    video.clearCameraRecording();
    camera.setCameraStartingState('ready');

    try {
      await cameraService.stopLiveInference();
    } catch { }

    showToast('info', 'Detection cards and details reset');
    addLog('Camera reset • Detection cards, counts, and metrics cleared.', 'info');
  };

  const handleStopStream = async () => {

    setIsRunning(false);
    setSelectedDetectionId(null);
    setDetections([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    inference.setFramesProcessed(0);
    inference.setFps(0);
    inference.setUptimeSeconds(0);
    setLastCameraFrame(undefined);
    sourceStateCache.current.camera = null;
    camera.setCameraStartingState('ready');
    camera.setIsStreaming(false);

    try {
      await cameraService.stopLiveInference();
    } catch { }
    try {
      await cameraService.stopStream();
    } catch { }

    showToast('info', 'Camera stream stopped • Cleared for fresh stream');
    addLog('Camera stream stopped • Canvas, overlays, and drawer cleared for fresh stream.', 'info');
  };

  const handleClearCameraRecord = () => {
    video.clearCameraRecording();
    camera.setCameraStartingState('ready');
    camera.setIsStreaming(false);
    cameraService.stopStream().catch(() => { });
  };

  // Wrap toggle/stop/resume to pass startVideoInference
  const handleToggleRunning = async () => {
    if (sourceType === 'uploaded-video') {
      if (!video.videoSessionId && !video.customVideoUrl) {
        uploadTriggerRef.current?.();
        return;
      }
    }
    if (sourceType === 'oak-camera' && video.cameraRecordSessionId) {
      if (!isRunning) {
        // GPU Contention Safety: release live camera claims before starting video inference on recording
        await cameraService.stopLiveInference().catch(() => { });
        await cameraService.stopStream().catch(() => { });
        camera.setIsStreaming(false);
      }
    }
    if ((sourceType === 'oak-camera' || sourceType === 'webcam') && !video.cameraRecordSessionId) {
      if (!isRunning && !camera.isStreaming) {
        // Stream not started yet: start both stream and inference together!

        await startCameraPipeline();
        return;
      }
    }
    await inference.handleToggleRunning(video.startVideoInference);
  };
  const handleStopInference = async () => {
    if (isVideoSource) {
      resetVideoRunAndClearSession();
      showToast('info', 'Inference stopped • Video cleared and ready for new run');
      addLog('Inference stopped • Canvas, detections, and cards cleared.', 'info');
      return;
    }

    camera.setCameraStartingState('ready');
    setSelectedDetectionId(null);
    // Clear last frames so the canvas goes blank
    setLastCameraFrame(undefined);
    setLastVideoFrame(undefined);
    // Clear source state cache so no stale data lingers
    sourceStateCache.current.video = null;
    sourceStateCache.current.camera = null;

    // Clear camera recording state (camera mode) first so UI clears instantly
    if (isCameraSource && video.cameraRecordSessionId) {
      video.clearCameraRecording();
    }

    // Clear stats/detections immediately and signal backend stop
    await inference.handleStopInference();

    // Stop camera streaming if it's a live camera source
    if (isCameraSource && camera.isStreaming) {
      camera.setIsStreaming(false);
      cameraService.stopStream().catch(() => { });
    }

    // Clear persisted video session while preserving sourceType
    clearVideoSessionState();
  };
  const handleResumeInference = async () => {
    if (sourceType === 'uploaded-video') {
      if (!video.videoSessionId && !video.customVideoUrl) {
        uploadTriggerRef.current?.();
        return;
      }

      void video.startVideoInference();
      return;
    }
    if ((sourceType === 'oak-camera' || sourceType === 'webcam') && !video.cameraRecordSessionId) {
      if (!camera.isStreaming || !camera.effectiveCameraConfig.connected) {
        // Automatically start both stream and inference if camera is not active

        await startCameraPipeline();
        return;
      }
    }
    inference.handleResumeInference(video.startVideoInference);
  };

  // ─── 13. Keyboard Shortcuts (using refs to avoid stale closures) ──
  const handleToggleRunningRef = React.useRef(handleToggleRunning);
  const handleTakeSnapshotRef = React.useRef(handleTakeSnapshot);
  const isCameraSourceRef = React.useRef(isCameraSource);
  useEffect(() => { handleToggleRunningRef.current = handleToggleRunning; });
  useEffect(() => { handleTakeSnapshotRef.current = handleTakeSnapshot; });
  useEffect(() => { isCameraSourceRef.current = isCameraSource; });

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.code === 'Space') { e.preventDefault(); handleToggleRunningRef.current(); }
      else if (e.code === 'KeyI') {
        if (isCameraSourceRef.current) {
          setFeedMode(m => m === 'raw' ? 'inference' : 'raw');
        }
      }
      else if (e.code === 'KeyS') { handleTakeSnapshotRef.current(); }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // ─── Desktop-app close/reload guard ──────────────────────────────
  // When inference is running, intercept Ctrl+R and window close attempts.
  // This prevents accidentally leaving the inference page mid-session.
  const isRunningRef = React.useRef(isRunning);
  useEffect(() => { isRunningRef.current = isRunning; }, [isRunning]);

  // Notify Electron main process of inference state for native close dialog
  useEffect(() => {
    try {
      (window as any).electronAPI?.setInferenceRunning?.(isRunning);
    } catch { }
  }, [isRunning]);

  useEffect(() => {
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      saveSessionState({
        sourceType: sourceTypeRef.current,

      });
      if (isRunningRef.current) {
        e.preventDefault();
        // Modern browsers require returnValue to be set for the dialog to show
        e.returnValue = 'Inference is still running. Are you sure you want to leave?';
        return e.returnValue;
      }
    };
    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => window.removeEventListener('beforeunload', handleBeforeUnload);
  }, []);

  // ─── 14. Theme Sync ───────────────────────────────────────────────
  useLayoutEffect(() => {
    if (typeof document === 'undefined') return;
    document.documentElement.setAttribute('data-theme', theme);
    document.body.setAttribute('data-theme', theme);
    document.documentElement.classList.remove('theme-pond-light', 'theme-pond-dark', 'theme-nature', 'dark');
    document.body.classList.remove('theme-pond-light', 'theme-pond-dark', 'theme-nature', 'dark');
    if (theme === 'pond-dark') {
      document.documentElement.classList.add('theme-pond-dark', 'dark');
      document.body.classList.add('theme-pond-dark', 'dark');
    } else if (theme === 'nature') {
      document.documentElement.classList.add('theme-nature', 'dark');
      document.body.classList.add('theme-nature', 'dark');
    } else {
      document.documentElement.classList.add('theme-pond-light');
      document.body.classList.add('theme-pond-light');
    }
    try { localStorage.setItem('sequencedetection-theme', theme); } catch { }
  }, [theme]);

  // ─── 15. Modal Scroll Lock ────────────────────────────────────────
  useEffect(() => {
    if (pendingSourceSwitch || settingsOpen || helpOpen) {
      lockScroll();
      return () => { unlockScroll(); };
    }
  }, [pendingSourceSwitch, settingsOpen, helpOpen]);

  // ─── 16. Auto-Switch Source When Camera Connects / Disconnects ────
  const prevCamConnectedRef = useRef<boolean>(camera.effectiveCameraConfig.connected);
  useEffect(() => {
    const isNowConnected = Boolean(camera.effectiveCameraConfig.connected);
    const wasConnected = prevCamConnectedRef.current;
    prevCamConnectedRef.current = isNowConnected;

    if (isNowConnected && !wasConnected) {
      if (!manualOfflineRef.current && !isRunning && !video.customVideoUrl) {
        setSourceType('oak-camera');
        addLog('OAK camera connected — switched to Live Camera mode.', 'info');
      }
    } else if (!isNowConnected && wasConnected) {
      manualOfflineRef.current = false;
      if (!isRunning && sourceType === 'oak-camera' && !video.cameraRecordSessionId) {
        setSourceType('uploaded-video');
        addLog('Camera offline — switched to Offline Video mode.', 'info');
      }
    }
  }, [camera.effectiveCameraConfig.connected, isRunning, sourceType, video.customVideoUrl, video.cameraRecordSessionId]);

  const handleModeChange = (mode: 'inference' | 'training') => {
    if (isRunning && mode === 'training') {
      showToast('warning', 'Stop inference before switching to Training');
      return;
    }
    if (recording.isRecording || recording.isSaving) {
      showToast('warning', 'Stop recording before switching mode');
      return;
    }
    if (mode === 'training' && pendingRecordedTrainingClipRef.current) {
      const clip = pendingRecordedTrainingClipRef.current;
      pendingRecordedTrainingClipRef.current = null;
      const trainingStore = useTrainingStore.getState();
      trainingStore.setSelectedDatasetVideo(clip.rawUrl, clip.filename, clip.recordingPath);
      trainingStore.setVideoMetadata({
        durationSeconds: clip.durationSeconds,
        durationFormatted: clip.durationFormatted,
        width: clip.width,
        height: clip.height,
        sizeBytes: clip.sizeBytes,
        sizeFormatted: clip.sizeFormatted,
      });
    }
    setAppMode(mode);
    addLog(`Switched view mode to: ${mode.toUpperCase()}`, 'info');
  };

  const handleToggleStream = () => {
    if (camera.isStreaming) {
      void handleStopStream();
    } else {
      void camera.startCameraStream();
    }
  };

  const handleDisconnectCamera = async () => {
    try {
      await cameraService.stopLiveInference().catch(() => {});
      await cameraService.stopStream().catch(() => {});
      await cameraService.stop().catch(() => {});
    } finally {
      camera.setCameraConfig((prev) => ({ ...prev, connected: false }));
      camera.setIsCameraDeviceActive(false);
      camera.setIsStreaming(false);
      camera.setCameraConnected(false);
      manualOfflineRef.current = false;
      setSourceType('uploaded-video');
      showToast('info', 'Camera disconnected — switched to Offline Video mode');
      addLog('Camera disconnected • Switched to Offline Video mode.', 'info');
    }
  };

  const handleCanvasRequestSwitchMode = (type: StreamSourceType) => {
    manualOfflineRef.current = type === 'uploaded-video';
    handleRequestSwitchMode(type);
  };

  // ═══════════════════════════════════════════════════════════════════
  // RENDER
  // ═══════════════════════════════════════════════════════════════════
  if (!systemInitialized) {
    return (
      <div
        data-theme={theme}
        className={`w-full min-w-full min-h-screen bg-[var(--bg-page)] text-[var(--text-primary)] ${theme === 'pond-dark' ? 'theme-pond-dark dark' : theme === 'nature' ? 'theme-nature dark' : 'theme-pond-light'
          }`}
      >
        <LandingScreen cameraConnected={camera.cameraConnected} onInitialize={handleInitializeSystem} />
      </div>
    );
  }

  return (
    <div
      data-theme={theme}
      className={`min-h-screen lg:h-screen lg:max-h-screen w-full min-w-full flex flex-col bg-[var(--bg-page)] text-[var(--text-primary)] overflow-hidden ${theme === 'pond-dark' ? 'theme-pond-dark dark' : theme === 'nature' ? 'theme-nature dark' : 'theme-pond-light'}`}
    >
      <div className="fixed inset-0 pointer-events-none opacity-20 bg-[radial-gradient(var(--accent-pond)_0.8px,transparent_0.8px)] [background-size:24px_24px]" />

      <Header
        theme={theme}
        onThemeChange={handleThemeChange}
        cameraConfig={camera.effectiveCameraConfig}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenHelp={() => setHelpOpen(true)}
        fps={fps}
        anomalyDetected={anomalyFinal.anomalyStatus.isAnomaly}
        onExitToLanding={() => { clearSessionState(); setSystemInitialized(false); }}
      />

      <div className="relative w-full max-w-[1720px] 2xl:max-w-[1920px] mx-auto px-3 sm:px-5 lg:px-6 pt-2 sm:pt-3 pb-2 sm:pb-3 flex flex-col flex-1 min-h-0 gap-2.5 sm:gap-3">
        <div className="w-full flex flex-col lg:flex-row items-stretch flex-1 min-h-0 gap-4">
          {appMode === 'training' ? (
            <>
              <main className="flex-1 w-full min-w-0 min-h-0 flex flex-col">
                <TrainingWorkspace
                  sourceType={sourceType}
                  isCameraConnected={camera.effectiveCameraConfig.connected}
                  isStreaming={camera.isStreaming}
                  cameraError={camera.cameraError}
                  cameraConfig={camera.effectiveCameraConfig}
                  isRecording={recording.isRecording}
                  isSavingRecording={recording.isSaving}
                  recordingDuration={recording.recordingDuration}
                  onToggleRecording={handleToggleRecording}
                  onStartStream={camera.startCameraStream}
                  onStopStream={handleStopStream}
                  onToggleStream={handleToggleStream}
                  onModeChange={handleModeChange}
                  onStartInference={handleToggleRunning}
                  onOpenCameraSettings={() => setSettingsOpen(true)}
                  onDisconnectCamera={handleDisconnectCamera}
                  onRetryConnection={camera.startCameraStream}
                  onRequestSwitchMode={(type) => {
                    manualOfflineRef.current = type === 'uploaded-video';
                    executeSwitchMode(type);
                  }}
                  onDeployToInference={(modelName) => {
                    setAppMode('inference');
                    selectAndLoadModel(modelName, false, isCameraSource);
                    addLog(`Deployed & selected trained model '${modelName}' for inference`, 'success');
                  }}
                  onShowToast={showToast}
                />
              </main>

              <TrainingSidebar
                sourceType={sourceType}
                isCameraConnected={camera.effectiveCameraConfig.connected}
                cameraConfig={camera.effectiveCameraConfig}
                onUpdateCameraConfig={(patch: any) => {
                  camera.setCameraConfig((prev) => ({ ...prev, ...patch }));
                }}
                isRecording={recording.isRecording || recording.isSaving}
                onShowToast={showToast}
              />
            </>
          ) : (
            <>
              <main className="flex-1 w-full min-w-0 min-h-0 flex flex-col">
                <DetectionCanvas
                  detections={anomalyFinal.activeDetections}
                  anomalyStatus={anomalyFinal.anomalyStatus}
                  feedMode={feedMode}
                  onFeedModeChange={setFeedMode}
                  isRunning={isRunning}
                  isStarting={isStarting}
                  onToggleRunning={handleToggleRunning}
                  onStopInference={handleStopInference}
                  onResumeInference={handleResumeInference}
                  isStreaming={camera.isStreaming}
                  onStopStream={handleStopStream}
                  onToggleStream={handleToggleStream}
                  appMode={appMode}
                  onModeChange={handleModeChange}
                  onDisconnectCamera={handleDisconnectCamera}
                  isRecording={recording.isRecording}
                  isSavingRecording={recording.isSaving}
                  recordingDuration={recording.recordingDuration}
                  onToggleRecording={handleToggleRecording}
                  onRequestSwitchMode={handleCanvasRequestSwitchMode}
                  fps={fps}
                  sourceType={sourceType}
                  customVideoUrl={video.customVideoUrl}
                  videoSessionId={video.videoSessionId}
                  selectedDetectionId={selectedDetectionId}
                  onSelectDetection={setSelectedDetectionId}
                  onCustomVideoUploaded={video.handleVideoUploaded}
                  onClearCustomVideo={handleClearCustomVideo}
                  cameraStartingState={camera.cameraStartingState}
                  onCameraDeviceChange={camera.setIsCameraDeviceActive}

                  videoDimensions={video.videoDimensions}
                  isCameraConnected={camera.effectiveCameraConfig.connected}
                  initialUploadFile={video.initialUploadFile}
                  recordedFile={recording.recordedFile}
                  clearRecording={recording.clearRecording}
                  isBackendConnected={isBackendConnected}
                  onRegisterTriggerUpload={(fn) => {
                    uploadTriggerRef.current = fn;
                    useInferenceStore.getState().setTriggerUploadFn(fn);
                  }}
                  lastCameraFrame={lastCameraFrame}
                  lastVideoFrame={lastVideoFrame}
                  onCaptureVideoFrame={setLastVideoFrame}
                  onRetryConnection={camera.startCameraStream}
                  onStartStream={camera.startCameraStream}
                  framesProcessed={inference.framesProcessed}
                  cameraRecordSessionId={video.cameraRecordSessionId}
                  cameraRecordUrl={video.cameraRecordUrl}
                  cameraRecordName={video.cameraRecordName}
                  onClearCameraRecord={handleClearCameraRecord}
                  cameraTargetFps={camera.effectiveCameraConfig.targetFps || 30}
                  recordingFormat={camera.effectiveCameraConfig.recordingFormat || 'MP4'}
                  cameraConfig={camera.effectiveCameraConfig}
                  cameraError={camera.cameraError}
                  onOpenCameraSettings={() => setSettingsOpen(true)}
                />
              </main>

              <SequenceSidebar
                isOpen={drawerOpen}
                onToggle={() => setDrawerOpen(!drawerOpen)}
                anomalyStatus={anomalyFinal.anomalyStatus}
                detections={anomalyFinal.activeDetections}
                metrics={metrics}
                selectedDetectionId={selectedDetectionId}
                onSelectDetection={setSelectedDetectionId}
                isStandby={isStandby}
                isRunning={isRunning}
                logs={logs}
                isCameraSource={isCameraSource}
                isCameraConnected={camera.effectiveCameraConfig.connected}
                cameraConfig={camera.effectiveCameraConfig}
                onUpdateCameraConfig={(patch: any) => {
                  camera.setCameraConfig((prev) => ({ ...prev, ...patch }));
                }}
                isRecording={recording.isRecording || recording.isSaving}
                onShowToast={showToast}
                onClearVideo={handleClearCustomVideo}
                hasActiveVideo={Boolean(video.customVideoUrl || video.customVideoName)}
              />
            </>
          )}
        </div>
      </div>

      {/* Safeguard modal for switching modes during active inference */}
      <Modal
        isOpen={Boolean(pendingSourceSwitch)}
        onClose={() => setPendingSourceSwitch(null)}
        title="Active Inference Running"
        description="Safeguard: Cannot switch mode while active"
        icon={<AlertTriangle className="w-5 h-5 text-[var(--accent-pond)]" />}
        footer={
          <div className="flex flex-col-reverse sm:flex-row sm:items-center sm:justify-end gap-2 w-full">
            <Button variant="secondary" onClick={() => setPendingSourceSwitch(null)}>Cancel</Button>
            <Button variant="primary" onClick={handleConfirmSwitchMode}>
              Stop &amp; Switch to {pendingSourceSwitch === 'oak-camera' ? 'Camera' : 'Video'}
            </Button>
          </div>
        }
      >
        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
          Inference is currently active on the stream. To switch between <span className="font-bold text-[var(--text-primary)]">Offline (Video)</span> and <span className="font-bold text-[var(--text-primary)]">Online (Camera)</span> modes, please stop the active inference process first.
        </p>
      </Modal>

      {toast && <Toast type={toast.type} message={toast.message} onClose={() => setToast(null)} />}

      <CameraSettingsModal
        isOpen={settingsOpen}
        onClose={() => {
          setSettingsOpen(false);
          void camera.refreshCameraConfig(true);
        }}
        onCameraDeleted={(deletedId) => {
          if (camera.cameraConfig.id === deletedId) {
            camera.setCameraConfig((prev) => ({
              ...prev,
              id: undefined,
              ipAddress: '',
              connectionType: undefined,
              hardwareId: undefined,
              connected: false,
            }));
            camera.setIsCameraDeviceActive(false);
            camera.setIsStreaming(false);
            camera.setCameraConnected(false);
          }
          void camera.refreshCameraConfig(true);
        }}
        onCameraDisconnected={() => {
          camera.setCameraConfig((prev) => ({ ...prev, connected: false }));
          camera.setIsCameraDeviceActive(false);
          camera.setIsStreaming(false);
          camera.setCameraConnected(false);
        }}
        config={camera.effectiveCameraConfig}
        isRecording={recording.isRecording || recording.isSaving}
        onSaveConfig={async (cfg) => {
          if (!cfg.id) {
            showToast('info', 'Add and connect a camera in DB first to persist camera settings.');
            return;
          }
          const safeFocus = (typeof cfg.focus === 'number' && cfg.focus >= 0) ? cfg.focus : 120;
          const safeCfg: typeof cfg = { ...cfg, focus: safeFocus };
          camera.setCameraConfig(safeCfg);
          try {
            const payload = {
              name: cfg.sourceName || 'OAK Camera',
              ip_address: cfg.ipAddress || undefined,
              connection_type: cfg.connectionType,
              resolution: cfg.resolution,
              fps: cfg.targetFps,
              rotation_angle: cfg.rotationAngle ?? 0,
              control_mode: cfg.controlMode ?? 'auto',
              exposure: cfg.exposure,
              gain: cfg.gain ?? cfg.iso,
              focus: safeFocus,
              brightness: cfg.brightness,
              contrast: cfg.contrast,
              auto_focus: cfg.autoFocus ?? false,
              auto_exposure: cfg.autoExposure ?? false,
              recording_format: cfg.recordingFormat || 'MP4',
            };
            const savedCamera = await cameraService.updateCamera(cfg.id, payload);
            if (savedCamera && savedCamera.id) {
              camera.setCameraConfig((prev) => ({ ...prev, ...safeCfg, id: savedCamera.id }));
            }
            if (camera.isCameraDeviceActive) {
              await cameraService.saveCameraControls({
                camera_id: cfg.id,
                control_mode: payload.control_mode,
                exposure: payload.exposure,
                gain: payload.gain,
                focus: payload.focus,
                brightness: payload.brightness,
                contrast: payload.contrast,
                auto_exposure: payload.auto_exposure,
                auto_focus: payload.auto_focus,
              }).catch(() => {});
            }
            showToast('success', 'Camera settings saved to database');
          } catch (e) {
            console.error(e);
            showToast('error', 'Failed to save camera to database');
          }
          addLog(`Camera configuration updated [${cfg.resolution} @ ${cfg.targetFps}fps]`, 'info');
        }}
        onReconnect={async (cfg) => {
          const targetConfig = cfg || camera.effectiveCameraConfig;
          const targetFps = targetConfig.targetFps || 30;
          const targetResolution = targetConfig.resolution || '1920x1080';
          const ipAddress = targetConfig.ipAddress || '';
          const isSameActiveCamera = Boolean(
            camera.cameraConfig.connected &&
            camera.cameraConfig.id &&
            targetConfig.id &&
            camera.cameraConfig.id === targetConfig.id
          );
          const wasOtherCameraLive = Boolean(
            camera.cameraConfig.connected &&
            camera.cameraConfig.id &&
            (!targetConfig.id || camera.cameraConfig.id !== targetConfig.id)
          );

          addLog(`Saving & connecting OAK camera at ${ipAddress || 'USB'} [${targetResolution} @ ${targetFps}fps]...`, 'info');

          try {
            // 1. Save latest config to database first so DB always has latest resolution, FPS, and IP
            const payload = {
              name: targetConfig.sourceName || 'OAK Camera',
              ip_address: ipAddress || undefined,
              connection_type: targetConfig.connectionType,
              hardware_id: targetConfig.hardwareId,
              resolution: targetResolution,
              fps: targetFps,
              rotation_angle: targetConfig.rotationAngle ?? 0,
              control_mode: targetConfig.controlMode ?? 'auto',
              exposure: targetConfig.exposure,
              gain: targetConfig.iso ?? targetConfig.gain,
              focus: targetConfig.focus,
              brightness: targetConfig.brightness,
              contrast: targetConfig.contrast,
              auto_focus: targetConfig.autoFocus,
              auto_exposure: targetConfig.autoExposure ?? true,
              is_enabled: wasOtherCameraLive ? undefined : true,
            };

            const savedCamera = targetConfig.id
              ? await cameraService.updateCamera(targetConfig.id, payload)
              : await cameraService.createCamera(payload);

            const updatedId = savedCamera?.id || targetConfig.id;

            // 2. When reconnecting the same active camera, stop running stream/pipeline first to rebuild cleanly.
            //    When switching to a different camera row, let backend check same-hardware conflict before stopping!
            if (isSameActiveCamera) {
              try {
                await cameraService.stopLiveInference();
              } catch { }
              try {
                await cameraService.stopStream();
              } catch { }
              try {
                await cameraService.stop();
              } catch { }
            }

            // 3. Connect & start pipeline with updated camera settings
            const startRes = await cameraService.start({
              camera_id: updatedId,
              ip_address: ipAddress || undefined,
            });

            if (startRes?.status === 'error') {
              throw new Error(startRes.message || 'Camera failed to connect');
            }

            camera.setCameraConfig((prev) => ({
              ...prev,
              ...targetConfig,
              id: updatedId,
              hardwareId: startRes?.hardware_id || savedCamera?.hardware_id || targetConfig.hardwareId,
              targetFps,
              resolution: targetResolution,
            }));

            camera.setIsCameraDeviceActive(true);

            // 4. Start the live video stream
            const streamRes = await cameraService.startStream();
            if (streamRes?.status === 'error') {
              throw new Error(streamRes.message || 'Failed to start stream');
            }

            camera.setIsStreaming(true);
            camera.setCameraStartingState('ready');
            camera.setCameraConnected(true);

            showToast('success', `Connected to OAK Camera [${targetResolution} @ ${targetFps} FPS]`);
            addLog(`OAK Camera connected successfully [${targetResolution} @ ${targetFps} FPS]`, 'success');
          } catch (err: any) {
            console.error('Camera connection error:', err);
            if (!wasOtherCameraLive) {
              camera.setIsCameraDeviceActive(false);
              camera.setIsStreaming(false);
              camera.setCameraConnected(false);
            }
            showToast('error', err.message || 'Failed to connect to camera');
            addLog(`Failed to connect to camera: ${err.message || 'Unknown error'}`, 'error');
            throw err;
          }
        }}
      />

      <HelpModal isOpen={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  );
}
