import { useState, useEffect, type MutableRefObject } from 'react';
import type { StreamSourceType, LogEntry } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { useInferenceStore } from '../store/inferenceStore';
import { useTrainingStore } from '../store/trainingStore';
import { loadModelSteps } from '../utils/modelService';
import { resetBBoxCache } from '../utils/mlDataMapper';
import { clearVideoSessionState, loadSessionState, saveSessionState } from '../utils/sessionPersistence';

export function useVideoPipeline({
  showToast,
  addLog,
  sourceType,
  isRunning,
  setIsRunning,
  setDetections,
  setFramesProcessed,
  setFps,
  setCameraStartingState,
  setSourceType,
  setIsStarting,
  setLastVideoFrame,
  pendingBackendResetRef,
}: {
  showToast: (type: 'error' | 'success' | 'info', message: string) => void;
  addLog: (message: string, level?: LogEntry['level']) => void;
  sourceType: StreamSourceType;
  isRunning: boolean;
  setIsRunning: (running: boolean) => void;
  setDetections: (detections: any[]) => void;
  setFramesProcessed: (count: number) => void;
  setFps: (fps: number) => void;
  setCameraStartingState: (state: any) => void;
  setSourceType: (type: StreamSourceType) => void;
  setIsStarting: (starting: boolean) => void;
  setLastVideoFrame?: (frame: string | undefined) => void;
  pendingBackendResetRef?: MutableRefObject<Promise<void> | null>;
}) {
  const _session = loadSessionState();
  const [customVideoUrl, setCustomVideoUrl] = useState<string | undefined>(_session?.customVideoUrl);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | undefined>(_session?.customVideoUrl);
  const [videoSessionId, setVideoSessionId] = useState<string | null>(_session?.videoSessionId ?? null);
  const [customVideoName, setCustomVideoName] = useState<string | undefined>(_session?.customVideoName);
  const [autoStartRecordedInference, setAutoStartRecordedInference] = useState(false);
  const [videoDimensions, setVideoDimensions] = useState<{ width: number; height: number } | null>(null);
  const [initialUploadFile, setInitialUploadFile] = useState<File | undefined>();

  // Dedicated state for camera recording sessions (kept inside Camera Inference Area)
  const [cameraRecordSessionId, setCameraRecordSessionId] = useState<string | null>(_session?.cameraRecordSessionId ?? null);
  const [cameraRecordUrl, setCameraRecordUrl] = useState<string | undefined>(_session?.cameraRecordUrl);
  const [cameraRecordName, setCameraRecordName] = useState<string | undefined>(_session?.cameraRecordName);

  const clearCameraRecording = () => {
    const prevRecId = cameraRecordSessionId;
    setCameraRecordSessionId(null);
    setCameraRecordUrl(undefined);
    setCameraRecordName(undefined);
    saveSessionState({ cameraRecordSessionId: null, cameraRecordUrl: undefined, cameraRecordName: undefined, isRunning: false });
    setVideoDimensions(null);
    setIsRunning(false);
    setIsStarting(false);
    useInferenceStore.getState().setVideoLoading(false);
    setDetections([]);
    setFramesProcessed(0);
    setFps(0);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    if (prevRecId) {
      fetch(`${getApiBaseUrl()}/video/reset/${prevRecId}`, { method: 'POST' }).catch(() => {});
    }
    addLog('Camera recording cleared • Returned to live camera feed.', 'info');
  };

  // Persist video & camera-recording session state on every change so Ctrl+R can reconnect
  useEffect(() => {
    saveSessionState({
      videoSessionId: videoSessionId ?? null,
      customVideoUrl,
      customVideoName,
      cameraRecordSessionId: cameraRecordSessionId ?? null,
      cameraRecordUrl,
      cameraRecordName,
    });
  }, [videoSessionId, customVideoUrl, customVideoName, cameraRecordSessionId, cameraRecordUrl, cameraRecordName]);

  // Custom uploaded video handler (Directly in video canvas)
  const handleVideoUploaded = async (
    url: string,
    name: string,
    sessionId?: string,
    isCameraRecording?: boolean
  ): Promise<void> => {
    const isRecordedStream = Boolean(isCameraRecording);
    setLastVideoFrame?.(undefined);
    setVideoDimensions(null);
    setAutoStartRecordedInference(false);

    if (isRecordedStream) {
      if (sessionId) {
        setVideoSessionId(sessionId);
      }
      setLocalPreviewUrl(url);
      setCustomVideoUrl(url);
      setCustomVideoName(name);
      setSourceType('uploaded-video');
      setCameraRecordSessionId(null);
      setCameraRecordUrl(undefined);
      setCameraRecordName(undefined);
      setCameraStartingState('ready');
      setDetections([]);
      setFramesProcessed(0);
      setFps(0);
      useInferenceStore.getState().resetStats();
      resetBBoxCache();

      // Only load procedural steps after video is uploaded
      const modelForRecorded = useInferenceStore.getState().activeModel;
      if (modelForRecorded) {
        await loadModelSteps(modelForRecorded);
      }

      if (sessionId) {
        setVideoSessionId(sessionId);
        // Strictly and immediately start fresh inference on the recorded video
        void startVideoInference(sessionId);
      } else {
        setIsRunning(false);
      }

      showToast('success', `Recorded video loaded. Starting inference...`);
      addLog(`Recorded video loaded: "${name}". Inference started strictly.`, 'info');
      return;
    }

    // If online camera is currently active, block upload with alert as per requirement (unless it's a recorded stream)
    const isCameraActive = (sourceType === 'oak-camera' || sourceType === 'webcam') && isRunning;
    if (isCameraActive) {
      showToast('error', 'Disable camera before uploading video');
      addLog('Blocked upload: Disable camera before uploading video', 'anomaly');
      return;
    }

    if (sessionId) {
      setVideoSessionId(sessionId);
    }

    if (name.toLowerCase().includes('_annotated') || name.toLowerCase().startsWith('annotated_')) {
      showToast('info', `Note: "${name}" is an already-annotated video. For clean inference, upload raw videos from D:/ml/test-videos/`);
      addLog(`Warning: "${name}" contains baked-in annotations from a previous run.`, 'anomaly');
    }

    // Always update local preview and customVideoUrl so the video frame shows immediately
    setLocalPreviewUrl(url);
    setCustomVideoUrl(url);
    setCustomVideoName(name);
    setSourceType('uploaded-video');
    setCameraStartingState('ready');

    // Clean slate: clear prior detections, frame counts, and stats for the new video
    setDetections([]);
    setFramesProcessed(0);
    setFps(0);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();

    // Only load procedural steps after video is uploaded
    const activeM = useInferenceStore.getState().activeModel;
    if (activeM) {
      await loadModelSteps(activeM);
    }

    if (sessionId) {
      setVideoSessionId(sessionId);
      // Strictly and immediately start inference on the uploaded video
      void startVideoInference(sessionId);
    } else {
      setIsRunning(false);
    }
    
    showToast('success', `Video uploaded. Starting inference...`);
    addLog(`Video loaded: "${name}". Inference started strictly.`, 'info');
  };

  const handleClearVideo = () => {
    setCustomVideoUrl(undefined);
    setLocalPreviewUrl(undefined);
    setVideoSessionId(null);
    setCustomVideoName(undefined);
    setVideoDimensions(null);
    setAutoStartRecordedInference(false);
    setInitialUploadFile(undefined);
    setLastVideoFrame?.(undefined);
    setIsRunning(false);
    setIsStarting(false);
    useInferenceStore.getState().setVideoLoading(false);
    setDetections([]);
    setFramesProcessed(0);
    setFps(0);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    clearVideoSessionState();
  };

  const startVideoInference = async (customSessionId?: string) => { 
    setDetections([]); 
    useInferenceStore.getState().resetStats(); 
    resetBBoxCache();
    let sid = customSessionId || videoSessionId;
    if (customSessionId && customSessionId !== videoSessionId) {
      setVideoSessionId(customSessionId);
    }
    if (!sid && (customVideoUrl || localPreviewUrl)) {
      const urlToTest = customVideoUrl || localPreviewUrl || '';
      const match = urlToTest.match(/\/video\/(?:stream|last_frame|raw)\/([a-zA-Z0-9_-]+)/);
      if (match && match[1]) {
        sid = match[1];
        setVideoSessionId(sid);
      }
    }
    if (!sid) {
      showToast('error', 'Upload a video before starting inference.');
      return;
    }
    setFramesProcessed(0);
    setFps(0);
    setDetections([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    setIsStarting(true);
    try {
      if (pendingBackendResetRef?.current) {
        await pendingBackendResetRef.current;
      }
      const selectedModel = useInferenceStore.getState().activeModel;
      if (selectedModel) {
        await loadModelSteps(selectedModel);
      }
      const saveOffline = useTrainingStore.getState().saveOfflineInference;
      const params = new URLSearchParams();
      if (selectedModel) params.set('model_name', selectedModel);
      params.set('save_results', String(saveOffline));
      const response = await fetch(`${getApiBaseUrl()}/video/start/${sid}?${params.toString()}`, { method: 'POST' });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || body.message || 'Unable to start inference');
      }
      setIsRunning(true);
      showToast('success', 'Inference started');
      addLog('Inference active on uploaded video.', 'success');
    } catch (error) {
      setIsRunning(false);
      showToast('error', error instanceof Error ? error.message : 'Unable to start inference');
    } finally {
      setIsStarting(false);
    }
  };

  // A camera recording is already a completed input video. Start its normal
  // uploaded-video inference flow automatically after the upload returns a
  // backend session ID, so Record -> review -> inference is one workflow.
  useEffect(() => {
    if (!autoStartRecordedInference || !videoSessionId || sourceType !== 'uploaded-video') return;
    setAutoStartRecordedInference(false);
    void startVideoInference();
  }, [autoStartRecordedInference, videoSessionId, sourceType]);

  return {
    customVideoUrl,
    setCustomVideoUrl,
    localPreviewUrl,
    setLocalPreviewUrl,
    videoSessionId,
    setVideoSessionId,
    customVideoName,
    setCustomVideoName,
    autoStartRecordedInference,
    setAutoStartRecordedInference,
    videoDimensions,
    setVideoDimensions,
    initialUploadFile,
    setInitialUploadFile,
    handleVideoUploaded,
    handleClearVideo,
    startVideoInference,
    cameraRecordSessionId,
    setCameraRecordSessionId,
    cameraRecordUrl,
    setCameraRecordUrl,
    cameraRecordName,
    setCameraRecordName,
    clearCameraRecording,
  };
}
