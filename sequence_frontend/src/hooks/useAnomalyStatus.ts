import { useMemo, useRef, useEffect } from 'react';
import type { AnomalyStatus, DetectionBox, LogEntry } from '../types';

export function useAnomalyStatus({
  hasActiveStream,
  isRunning,
  isStarting,
  isCameraSource,
  framesProcessed,
  backendStats,
  addLog,
  detections,
}: {
  hasActiveStream: boolean;
  isRunning: boolean;
  isStarting: boolean;
  isCameraSource: boolean;
  framesProcessed: number;
  backendStats: any;
  addLog: (message: string, level?: LogEntry['level']) => void;
  detections: DetectionBox[];
}) {
  const activeDetections = useMemo(() => {
    if (!hasActiveStream && detections.length === 0) return [];
    return detections;
  }, [hasActiveStream, detections]);

  const verdict = backendStats.verdict ?? null;

  const anomalyStatus: AnomalyStatus = useMemo(() => {
    if (!hasActiveStream && detections.length === 0) {
      return {
        isAnomaly: false,
        type: 'NONE',
        message: isCameraSource ? 'NO CAMERA' : 'STANDBY',
        subMessage: isCameraSource
          ? 'No camera connected'
          : 'Waiting for video stream...',
        verdict: null,
      };
    }

    const hasInferenceResult = framesProcessed > 0 || detections.length > 0;

    if (!isRunning && !hasInferenceResult) {
      return {
        isAnomaly: false,
        type: 'NONE',
        message: isCameraSource
          ? (hasActiveStream ? 'LIVE STREAM' : 'READY')
          : (hasActiveStream ? 'VIDEO READY' : 'STANDBY'),
        subMessage: isCameraSource
          ? (hasActiveStream ? 'Live camera feed active • Click Start Inference' : 'Camera ready • Click Start Stream or Start Inference')
          : (hasActiveStream ? 'Video loaded • Click Start Inference to begin analysis' : 'Waiting for video stream...'),
        verdict: null,
      };
    }

    const mlStatus = String(backendStats.ml_status || backendStats.status || '');
    const statusColor = backendStats.status_color ? String(backendStats.status_color) : undefined;
    const isAnomaly =
      mlStatus === 'OUT OF ORDER' ||
      mlStatus === 'ANOMALY' ||
      verdict === 'ANOMALY';

    const mlSeq = Array.isArray(backendStats.sequence) ? backendStats.sequence : [];
    const rawSteps = Array.isArray(backendStats.steps) ? backendStats.steps : [];
    const activeItem =
      mlSeq.find((s: any) => typeof s === 'object' && (s.kind === 'doing' || s.kind === 'taken' || s.kind === 'confirming' || s.kind === 'warning'))
      || rawSteps.find((s: any) => s.kind === 'doing' || s.kind === 'taken' || s.kind === 'confirming' || s.kind === 'warning' || s.status === 'doing' || s.status === 'confirming');
    const inProgStep = Array.isArray(backendStats.in_progress) && backendStats.in_progress.length > 0 ? Number(backendStats.in_progress[0]) : null;
    const doing = activeItem ? Number(activeItem.step ?? activeItem.id) : inProgStep;
    const doingLabel = activeItem?.label ? String(activeItem.label) : undefined;
    const anomalyDetails = Array.isArray(backendStats.anomalies) && backendStats.anomalies.length > 0
      ? backendStats.anomalies.join(' • ')
      : '';
    const hasWarnings = Boolean(
      (Array.isArray(backendStats.warnings) && backendStats.warnings.length > 0) ||
      mlSeq.some((s: any) => typeof s === 'object' && s.kind === 'warning')
    );

    return {
      isAnomaly,
      type: isAnomaly ? 'ANOMALY' : (hasWarnings || verdict === 'UNCERTAIN') ? 'DEVIATION' : 'NONE',
      message: verdict || mlStatus || (isStarting ? 'STARTING' : ''),
      mlStatus,
      statusColor,
      subMessage: isAnomaly
        ? (anomalyDetails || mlStatus)
        : doingLabel || mlStatus,
      doingStep: doing,
      doingLabel,
      verdict,
      detectedCount: detections.length,
      expectedCount: backendStats.steps_total ?? 0,
    };
  }, [hasActiveStream, detections, isCameraSource, framesProcessed, isRunning, isStarting, verdict, backendStats]);

  const prevAnomalyRef = useRef(anomalyStatus.isAnomaly);
  const isAnomaly = anomalyStatus.isAnomaly;
  const subMessage = anomalyStatus.subMessage;

  useEffect(() => {
    if (!hasActiveStream || !isRunning) {
      prevAnomalyRef.current = false;
      return;
    }
    if (prevAnomalyRef.current !== isAnomaly) {
      if (isAnomaly) {
        addLog(`Sequence Deviation: ${subMessage}`, 'anomaly');
      } else {
        addLog(`Sequence Normalized: In proper order`, 'success');
      }
      prevAnomalyRef.current = isAnomaly;
    }
  }, [isAnomaly, subMessage, addLog, hasActiveStream, isRunning]);

  return {
    activeDetections,
    anomalyStatus,
  };
}
