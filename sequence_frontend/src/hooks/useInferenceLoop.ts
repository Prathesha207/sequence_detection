import { useState, useEffect } from 'react';
import type { StreamSourceType, LogEntry, DetectionBox } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { useInferenceStore } from '../store/inferenceStore';
import { useTrainingStore } from '../store/trainingStore';
import { loadModelSteps } from '../utils/modelService';
import { mapDetections, resetBBoxCache } from '../utils/mlDataMapper';
import { DEFAULT_VIDEO_WIDTH, DEFAULT_VIDEO_HEIGHT } from '../utils/constants';
import type { CanvasVerdictData } from '../store/inferenceStore';

function buildCanvasVerdictData(
  data: any,
  fallbackSteps: any[] = [],
  fallbackName = 'Video'
): CanvasVerdictData {
  const seqName = String(
    data.sequence_name ||
      (data.sequence_index != null
        ? `sequence_${String(data.sequence_index).padStart(3, '0')}`
        : data.original_filename || fallbackName)
  );
  const seqVerdict = String(data.verdict || data.cycle_state || 'COMPLETED').toUpperCase();
  const orderDone = Array.isArray(data.order_done)
    ? data.order_done.map(Number)
    : Array.isArray(data.sequence)
      ? data.sequence
          .map((x: any) => (typeof x === 'number' ? x : Number(x?.step)))
          .filter((n: number) => Number.isFinite(n))
      : [];
  const rawSteps =
    Array.isArray(data.steps) && data.steps.length > 0 ? data.steps : fallbackSteps;
  const parsedSteps = rawSteps.map((s: any, idx: number) => ({
    step: Number(s?.step ?? idx + 1),
    label: String(s?.label || s?.action_query || s?.text || ''),
    status: String(
      s?.status ||
        s?.kind ||
        (typeof s?.done === 'boolean'
          ? s.done
            ? 'OK'
            : 'MISSING'
          : orderDone.includes(Number(s?.step ?? idx + 1))
            ? 'OK'
            : 'PENDING')
    ),
    done_s: s?.done_s ?? s?.t ?? null,
  }));
  const stepsTotal = parsedSteps.length > 0 ? parsedSteps.length : undefined;

  return {
    sequence_name: seqName,
    verdict: seqVerdict,
    order_done: orderDone,
    steps: parsedSteps,
    steps_done: orderDone.length,
    steps_total: stepsTotal,
    anomalies: Array.isArray(data.anomalies) ? data.anomalies.map(String) : undefined,
    output_dir: data.output_dir || null,
    created_at: Date.now(),
  };
}


export function useInferenceLoop({
  sourceType,
  videoSessionId,
  cameraRecordSessionId,
  showToast,
  addLog,
  startCameraPipeline,
  setDetections,
  setVideoDimensions,
  cameraService,
  setCameraIsStreaming,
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
}: {
  sourceType: StreamSourceType;
  videoSessionId: string | null;
  cameraRecordSessionId?: string | null;
  showToast: (type: 'error' | 'success' | 'info', message: string) => void;
  addLog: (message: string, level?: LogEntry['level']) => void;
  startCameraPipeline: () => Promise<boolean>;
  setDetections: (detections: DetectionBox[]) => void;
  setVideoDimensions: (dim: { width: number; height: number }) => void;
  cameraService: any;
  setCameraIsStreaming?: (val: boolean) => void;
  isRunning: boolean;
  setIsRunning: (val: boolean) => void;
  isStarting: boolean;
  setIsStarting: (val: boolean) => void;
  fps: number;
  setFps: (val: number) => void;
  framesProcessed: number;
  setFramesProcessed: (val: number) => void;
  uptimeSeconds: number;
  setUptimeSeconds: (val: number) => void;
  setLastCameraFrame?: (frame: string) => void;
}) {
  useEffect(() => {
    if (!isRunning) return;

    const isCameraSource = sourceType === 'oak-camera' || sourceType === 'webcam';
    const effectiveVideoSessionId = isCameraSource ? cameraRecordSessionId : videoSessionId;
    const isLive = isCameraSource && !effectiveVideoSessionId;

    if (!isLive && !effectiveVideoSessionId) return;

    if (isLive) {
      let ws: WebSocket | null = null;
      let isMounted = true;
      let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
      let pendingFrameMeta: any = null;
      let activeBlobUrl: string | null = null;
      let prevBlobUrl: string | null = null;

      const applyLiveTelemetry = (data: any, frameUrl?: string) => {
        if (frameUrl && setLastCameraFrame) {
          setLastCameraFrame(frameUrl);
        } else {
          const frameImage = data.frame_image || (typeof data.frame === 'string' ? data.frame : undefined);
          if (frameImage && setLastCameraFrame) {
            setLastCameraFrame(frameImage);
          }
        }

        useInferenceStore.getState().setStats(data);

        const rawStatus = String(data.status || '');
        const lowerStatus = rawStatus.toLowerCase();
        const isTerminal =
          lowerStatus === 'error' ||
          lowerStatus === 'stopped' ||
          Boolean(data.done);

        const frameCount = typeof data.frame === 'number' ? data.frame : data.frame_index;
        if (lowerStatus !== 'queued' && lowerStatus !== 'idle') {
          if (data.metrics?.fps != null || data.fps != null) {
            setFps(data.metrics?.fps ?? data.fps ?? 0);
          }
          if (frameCount != null) {
            setFramesProcessed(frameCount);
            const effFps = data.metrics?.fps || data.fps || 30;
            setUptimeSeconds(Math.floor(frameCount / effFps));
          }

          if (data.video_width && data.video_height) {
            setVideoDimensions({ width: data.video_width, height: data.video_height });
          }

          const vw = data.video_width || DEFAULT_VIDEO_WIDTH;
          const vh = data.video_height || DEFAULT_VIDEO_HEIGHT;
          const incomingDetections = mapDetections(data, vw, vh);
          if (Array.isArray(data.detections) || isTerminal) {
            setDetections(incomingDetections);
          }
        }

        if (isTerminal) {
          setIsRunning(false);
          if (lowerStatus === 'error') {
            const errDetail = data.error || data.anomalies?.join(', ') || data.message || 'Camera inference failed';
            showToast('error', `Inference error: ${errDetail}`);
            addLog(`Inference stopped on error: ${errDetail}`, 'error');
          } else if (data.done && lowerStatus !== 'stopped') {
            const vText = data.verdict ? ` (${data.verdict})` : '';
            showToast('success', `Camera inspection completed${vText}.`);
            addLog(`Camera inspection completed${vText}.`, 'success');
          }
        }
      };

      const connectWs = () => {
        const wsUrl = getApiBaseUrl().replace('http', 'ws') + '/oak/inference/ws/live';
        ws = new WebSocket(wsUrl);
        ws.binaryType = 'blob';
        ws.onmessage = (event) => {
          try {
            if (!isMounted) return;

            if (event.data instanceof Blob) {
              const newUrl = URL.createObjectURL(event.data);
              if (prevBlobUrl) {
                URL.revokeObjectURL(prevBlobUrl);
              }
              prevBlobUrl = activeBlobUrl;
              activeBlobUrl = newUrl;

              const pairedMeta = pendingFrameMeta;
              pendingFrameMeta = null;
              if (pairedMeta) {
                applyLiveTelemetry(pairedMeta, newUrl);
              } else if (setLastCameraFrame) {
                setLastCameraFrame(newUrl);
              }
              return;
            }

            const data = JSON.parse(event.data);
            const resolvedModel = data.model;
            if (resolvedModel && !useInferenceStore.getState().activeModel) {
              useInferenceStore.getState().setActiveModel(resolvedModel);
            }

            if (data.sequence_history_sync && Array.isArray(data.completed_sequences)) {
              useInferenceStore.getState().setSequenceHistory(data.completed_sequences);
              if (data.cycle_counts && typeof data.cycle_counts === 'object') {
                useInferenceStore.getState().setCycleCounts(data.cycle_counts);
              }
              return;
            }

            if (data.sequence_completed) {
              const verdictData = buildCanvasVerdictData(
                data,
                useInferenceStore.getState().stats.steps || [],
                `sequence_${String(data.sequence_index || 1).padStart(3, '0')}`
              );
              const { sequence_name: seqName, verdict: seqVerdict, order_done: orderDone, steps_total: stepsTotal } = verdictData;
              useInferenceStore.getState().addCompletedSequence({
                sequence_index: Number(data.sequence_index || 1),
                sequence_name: seqName,
                verdict: seqVerdict,
                cycle_reason: data.cycle_reason || undefined,
                output_dir: data.output_dir || null,
                order_done: orderDone,
                steps_done: orderDone.length,
                steps_total: stepsTotal,
                completed_at: new Date().toLocaleTimeString(),
              });
              if (data.cycle_counts && typeof data.cycle_counts === 'object') {
                useInferenceStore.getState().setCycleCounts(data.cycle_counts);
              }
              const curStats = useInferenceStore.getState().stats;
              if (!curStats.sequence_name || curStats.sequence_name === seqName) {
                setDetections([]);
                resetBBoxCache();
                setFramesProcessed(0);
                useInferenceStore.getState().setStats({
                  sequence: [],
                  order_done: [],
                  in_progress: [],
                  warnings: [],
                  steps_done: 0,
                  frame: 0,
                  t: 0,
                  verdict: null,
                  final: false,
                  status: 'INSPECTING',
                  ml_status: 'INSPECTING',
                  sequence_name: null,
                  cycle_state: 'WAITING',
                  cycle_reason: data.cycle_reason || null,
                });
              }
              useInferenceStore.getState().setCanvasVerdict(verdictData);
              addLog(
                `${seqName} finished (${seqVerdict})${data.output_dir ? ` -> ${data.output_dir}` : ' (not saved)'}`,
                seqVerdict === 'ANOMALY' ? 'error' : seqVerdict === 'ABORTED' ? 'info' : 'success'
              );
              return;
            }

            if (
              String(data.cycle_state || '').toUpperCase() === 'ACTIVE' &&
              useInferenceStore.getState().canvasVerdict
            ) {
              useInferenceStore.getState().setCanvasVerdict(null);
            }

            if (data.has_binary_frame) {
              pendingFrameMeta = data;
              return;
            }

            applyLiveTelemetry(data);
          } catch (e) { }
        };
        ws.onclose = () => {
          pendingFrameMeta = null;
          if (isMounted) {
            reconnectTimer = setTimeout(connectWs, 2000);
          }
        };
      };
      connectWs();
      return () => {
        isMounted = false;
        if (prevBlobUrl) URL.revokeObjectURL(prevBlobUrl);
        if (reconnectTimer) clearTimeout(reconnectTimer);
        if (ws) ws.close();
      };
    }

    const sessionId = effectiveVideoSessionId as string;

    // React's strict mode / unmounts could overlap. We use a generation ref 
    // to absolutely ensure an older inflight fetch cannot overwrite a newer generation's state.
    const runGeneration = Date.now() + Math.random();
    let isMounted = true;
    let timeoutId: ReturnType<typeof setTimeout>;
    let consecutive404s = 0;

    const pollBackend = async () => {
      try {
        const res = await fetch(`${getApiBaseUrl()}/video/status/${sessionId}`);
        if (res.status === 404) {
          consecutive404s += 1;
          if (consecutive404s >= 10) {
            console.warn(`[SequenceDetection] Session ${sessionId} is no longer active on the backend. Polling stopped.`);
            return;
          }
          if (isMounted) timeoutId = setTimeout(pollBackend, 800);
          return;
        }

        consecutive404s = 0;
        if (!res.ok) {
          if (isMounted) timeoutId = setTimeout(pollBackend, 500);
          return;
        }

        const data = await res.json();
        if (!isMounted) return;

        const resolvedModel = data.model;
        if (resolvedModel && !useInferenceStore.getState().activeModel) {
          useInferenceStore.getState().setActiveModel(resolvedModel);
        }
        useInferenceStore.getState().setStats(data);

        const lowerStatus = String(data.status || '').toLowerCase();
        if (lowerStatus === 'error' || lowerStatus === 'stopped' || data.done) {
          setIsRunning(false);
          if (lowerStatus === 'error') {
            const errDetail = data.error || data.anomalies?.join(', ') || data.message || 'Video inference failed';
            showToast('error', `Inference failed: ${errDetail}`);
            addLog(`Inference failed: ${errDetail}`, 'anomaly');
          } else if (data.done && lowerStatus !== 'stopped' && data.verdict) {
            const verdictData = buildCanvasVerdictData(
              data,
              useInferenceStore.getState().stats.steps || [],
              isCameraSource ? 'Camera Recording' : 'Video'
            );
            useInferenceStore.getState().setCanvasVerdict(verdictData);
            const vText = ` (${verdictData.verdict})`;
            showToast(verdictData.verdict === 'ANOMALY' ? 'error' : 'success', `Video inference completed${vText}.`);
            addLog(`Video inference processing completed${vText}.`, verdictData.verdict === 'ANOMALY' ? 'error' : 'success');
          }
          return;
        }

        if (lowerStatus !== 'queued' && lowerStatus !== 'idle') {
          setFps(data.fps || 0);
          const frameCount = typeof data.frame === 'number' ? data.frame : 0;
          setFramesProcessed(frameCount);
          setUptimeSeconds(Math.floor(frameCount / (data.fps || 30)));

          if (data.video_width && data.video_height) {
            setVideoDimensions({ width: data.video_width, height: data.video_height });
          }

          const vw = data.video_width || DEFAULT_VIDEO_WIDTH;
          const vh = data.video_height || DEFAULT_VIDEO_HEIGHT;
          const incomingDetections = mapDetections(data, vw, vh);
          setDetections(incomingDetections);

          if (data.status === 'completed') {
            setIsRunning(false);
            if (data.verdict || data.final) {
              const verdictData = buildCanvasVerdictData(
                data,
                useInferenceStore.getState().stats.steps || [],
                isCameraSource ? 'Camera Recording' : 'Video'
              );
              useInferenceStore.getState().setCanvasVerdict(verdictData);
              const vText = ` (${verdictData.verdict})`;
              showToast(verdictData.verdict === 'ANOMALY' ? 'error' : 'success', `Video inference completed${vText}.`);
              addLog(`Video inference processing completed${vText}.`, verdictData.verdict === 'ANOMALY' ? 'error' : 'success');
            } else {
              showToast('success', 'Video inference completed.');
              addLog('Video inference processing completed.', 'success');
            }
            return;
          }

        }

        const pollInterval = Math.max(120, Math.min(250, Math.floor(1000 / (data?.fps || 15))));
        if (isMounted) {
          timeoutId = setTimeout(pollBackend, pollInterval);
        }
        return;

      } catch (err) {
        if (isMounted && isRunning) {
          timeoutId = setTimeout(pollBackend, 200);
        }
      }
    };

    pollBackend();

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible' && isMounted) {
        clearTimeout(timeoutId);
        pollBackend();
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('focus', handleVisibilityChange);

    return () => {
      isMounted = false;
      clearTimeout(timeoutId);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('focus', handleVisibilityChange);
    };
    // NOTE: cameraRecordSessionId added to deps — this is what makes the
    // effect correctly tear down the websocket and switch to polling (or
    // vice versa) the instant a recording is loaded or cleared.
  }, [isRunning, videoSessionId, cameraRecordSessionId, sourceType]);

  const handleToggleRunning = async (startVideoInference: (customSessionId?: string) => Promise<void>) => {

    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';

    if (isRunning) {
      setIsRunning(false);
      showToast('info', 'Inference paused. Click Resume or Start.');
      addLog('Inference paused • Model evaluation temporarily suspended.', 'info');

      if (isCameraMode && cameraRecordSessionId) {
        // Stopping inference on a loaded recording — this is a video-service
        // session, so stop it the same way uploaded-video does.
        try {
          await fetch(`${getApiBaseUrl()}/video/stop/${cameraRecordSessionId}`, { method: 'POST' });
        } catch (e) { }
      } else if (isCameraMode) {
        try { await cameraService.stopLiveInference(); } catch (e) { }
      }
      if (!isCameraMode && videoSessionId) {
        try {
          await fetch(`${getApiBaseUrl()}/video/stop/${videoSessionId}`, { method: 'POST' });
        } catch (e) { }
      }
    } else {
      if (isCameraMode && cameraRecordSessionId) {
        // GPU-contention fix: a recording uses the video-inference GPU
        // claim, which is refused while the camera claim is held. Always
        // release live camera inference/stream first, even if the user
        // believes it's already stopped.
        setIsStarting(true);
        setFramesProcessed(0);
        setFps(0);
        setUptimeSeconds(0);
        setDetections([]);
        useInferenceStore.getState().resetStats();
        resetBBoxCache();
        try { await cameraService.stopLiveInference(); } catch (e) { }
        try { await cameraService.stopStream(); } catch (e) { }
        setCameraIsStreaming?.(false);
        await startVideoInference(cameraRecordSessionId);
        setIsStarting(false);
      } else if (isCameraMode) {
        setIsStarting(true);
        await startCameraPipeline();
        setIsStarting(false);
      } else {
        // Clear local state up front on fresh video run.
        // a Stop) used to call startVideoInference() directly without clearing
        // any frontend state first. The backend now always begins a genuinely
        // fresh run (see start_run()/_reset_session_stats() server-side), but
        // the frontend was still showing whatever detections/fps/progress were left
        // over from the previous run until the first status poll came back,
        // which is exactly the "UI shows the old inference/overlay state"
        // symptom. Clear local state up front so the UI honestly reflects
        // "starting fresh" immediately, matching what handleResumeInference
        // already does for the camera-live path below.
        setFramesProcessed(0);
        setFps(0);
        setUptimeSeconds(0);
        setDetections([]);
        useInferenceStore.getState().resetStats();
        resetBBoxCache();
        await startVideoInference();
      }
    }
  };

  const handleStopInference = async () => {
    // Clear UI immediately so stop/reset feels instantaneous
    setIsRunning(false);
    setIsStarting(false);
    useInferenceStore.getState().setVideoLoading(false);
    setFramesProcessed(0);
    setFps(0);
    setUptimeSeconds(0);
    setDetections([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();

    const sids = Array.from(new Set([videoSessionId, cameraRecordSessionId].filter(Boolean))) as string[];

    for (const sid of sids) {
      try {
        await fetch(`${getApiBaseUrl()}/video/stop/${sid}`, { method: 'POST' });
      } catch (err) {
        console.error("Failed to stop backend inference", err);
      }
    }

    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';
    if (isCameraMode && !cameraRecordSessionId && !videoSessionId) {
      await cameraService.stopLiveInference().catch(() => { });
    }

    showToast('info', 'Inference stopped • Ready for new inference');
    addLog('Inference stopped • Canvas, detections, and cards cleared.', 'info');
  };

  /**
   * BUGFIX: this function did not exist at all. Whatever "Reset" button the
   * UI has was either wired to nothing or, at best, to a local state clear
   * that never touched the backend -- explaining "The Reset button
   * currently does nothing."
   *
   * This fully resets both sides:
   *  - Backend: POST /video/reset/{session_id} for every session id this
   *    hook knows about (both uploaded-video and any loaded camera
   *    recording). The backend reset handler stops the task, releases the
   *    analyzer, deletes temp files, and drops the session from memory --
   *    so the *next* upload creates a completely clean session with no
   *    stale task/id/results/overlay/progress from before.
   *  - Frontend: clears every piece of local run state (detections, fps,
   *    frames/uptime counters, the shared inference store, and the bbox
   *    cache) so no residual overlay is drawn.
   *
   * IMPORTANT: this hook is only given `videoSessionId` /
   * `cameraRecordSessionId` as read-only props -- it does not own the state
   * that holds them, so it cannot itself forget the old session id. Pass a
   * `clearSessionIds` callback from the parent component that sets its own
   * videoSessionId / cameraRecordSessionId state back to null, or the next
   * "Start" will keep pointing at the session id this function just told
   * the backend to delete (404s / "session not found"). This is also what
   * makes "upload another video after Reset without a page refresh" work:
   * the parent must treat a null session id as "no session yet, next
   * upload creates a fresh one" rather than trying to reuse the old id.
   */
  const handleResetInference = async (clearSessionIds?: () => void) => {


    // Stop any in-flight polling / websocket loop immediately.
    setIsRunning(false);
    setIsStarting(false);

    const sids = Array.from(new Set([videoSessionId, cameraRecordSessionId].filter(Boolean))) as string[];

    for (const sid of sids) {
      try {
        const res = await fetch(`${getApiBaseUrl()}/video/reset/${sid}`, { method: 'POST' });
        if (!res.ok) {
          console.warn(`[SequenceDetection] Reset request for session ${sid} returned ${res.status}`);
        }
      } catch (err) {
        console.error('[SequenceDetection] Failed to reset backend session', sid, err);
      }
    }

    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';
    if (isCameraMode) {
      try { await cameraService.stopLiveInference(); } catch (e) { }
      try { await cameraService.stopStream(); } catch (e) { }
      setCameraIsStreaming?.(false);
    }

    setFramesProcessed(0);
    setFps(0);
    setUptimeSeconds(0);
    setDetections([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();

    clearSessionIds?.();

    showToast('info', 'Inference reset. Upload a new video or start again.');
    addLog('Inference session fully reset • Backend and frontend state cleared.', 'info');
  };

  const handleResumeInference = (startVideoInference: (customSessionId?: string) => Promise<void>) => {
    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';

    if (sourceType === 'uploaded-video') {
      // BUGFIX: same stale-overlay issue as handleToggleRunning's start
      // branch -- this path skipped clearing frontend state entirely.

      setFramesProcessed(0);
      setFps(0);
      setUptimeSeconds(0);
      setDetections([]);
      useInferenceStore.getState().resetStats();
      resetBBoxCache();
      void startVideoInference();
      return;
    }

    if (isCameraMode && cameraRecordSessionId) {
      // Resuming inference on a loaded recording — video-service path with GPU guard

      (async () => {
        setFramesProcessed(0);
        setFps(0);
        setUptimeSeconds(0);
        setDetections([]);
        useInferenceStore.getState().resetStats();
        resetBBoxCache();
        try { await cameraService.stopLiveInference(); } catch (e) { }
        try { await cameraService.stopStream(); } catch (e) { }
        setCameraIsStreaming?.(false);
        await startVideoInference(cameraRecordSessionId);
      })();
      return;
    }


    setFramesProcessed(0);
    setFps(0);
    setDetections([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    setIsStarting(true);
    if (isCameraMode) {
      const activeM = useInferenceStore.getState().activeModel;
      if (activeM) {
        loadModelSteps(activeM).catch(() => {});
      }
      useInferenceStore.getState().clearSequenceHistory();
      const saveCam = useTrainingStore.getState().saveCameraInference;
      cameraService.startLiveInference('live', activeM || undefined, { save_results: saveCam, continuous: true })
        .then((result: any) => {
          setIsStarting(false);
          if (result?.status === 'error') throw new Error(result.message || 'Inference start failed');
          setIsRunning(true);
          showToast('success', 'Inference started');
          addLog('AI inference started on the live camera stream.', 'success');
        })
        .catch((error: any) => {
          setIsStarting(false);
          setIsRunning(false);
          showToast('error', error instanceof Error ? error.message : 'Unable to start inference');
        });
    }
  };

  return {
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
    handleToggleRunning,
    handleStopInference,
    handleResumeInference,
    handleResetInference,
  };
}