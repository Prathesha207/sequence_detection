export type ThemeMode = 'pond-light' | 'pond-dark' | 'nature';

export type StreamSourceType = 'oak-camera' | 'uploaded-video' | 'webcam';

export type StepStatus =
  | 'waiting'
  | 'doing'
  | 'taken'
  | 'confirming'
  | 'warning'
  | 'done'
  | 'out_of_order'
  | 'undone'
  | 'missing'
  | 'OK'
  | 'OUT OF ORDER'
  | 'REMOVED'
  | 'MISSING'
  | 'UNCERTAIN';

export interface MLSequenceItem {
  kind?: string;
  step: number;
  label: string;
  t?: number | null;
  took?: number | null;
  in_order?: boolean | null;
  detected?: number | null;
  note?: string;
  text?: string;
  color?: string;
}

export interface SOPStep {
  id: number;
  step?: number;
  label: string;
  st: StepStatus;
  kind?: string;
  status?: string;
  at?: number | null;        // Time in seconds when step finished
  t?: number | null;         // ML raw completion/event time in seconds
  took?: number | null;      // Duration in seconds
  start_s?: number | null;   // Final report start time
  done_s?: number | null;    // Final report completion time
  duration_s?: number | null;// Final report duration
  shown_at_s?: number | null;
  found_after_s?: boolean;
  det?: number | null;       // Detection %
  detected?: number | null;
  detected_pct?: number | null;
  in_order?: boolean | null;
  taken?: boolean;
  note?: string;
  evidence?: string;
  text?: string;
  color?: string;
}

export interface SOPModel {
  name: string;
  model_type: string;
  num_steps: number;
  labels: string[];
  is_active: boolean;
  at?: string;
  action?: boolean;
}

export interface DetectionBox {
  id: string | number;
  species: string;
  confidence: number;
  isAnomaly?: boolean;
  x: number; // percentage 0 - 100
  y: number; // percentage 0 - 100
  width: number;
  height: number;
  bbox?: [number, number, number, number];
}

export type DetectionEntity = DetectionBox;

export type AnomalyType = 'NONE' | 'ANOMALY' | 'DEVIATION' | 'UNKNOWN';

export interface AnomalyStatus {
  isAnomaly: boolean;
  type: AnomalyType | string;
  message: string;
  subMessage: string;
  mlStatus?: string;
  statusColor?: string;
  doingStep?: number | null;
  doingLabel?: string;
  verdict?: 'NORMAL' | 'ANOMALY' | 'UNCERTAIN' | null;
  detectedCount?: number;
  expectedCount?: number;
}

export interface CameraConfig {
  id?: number;
  sourceName: string;
  resolution: '1920x1080' | '1280x720';
  targetFps: number;
  recordingFormat?: 'AVI' | 'MP4' | 'FFV1';
  rotationAngle?: number;
  controlMode?: 'auto' | 'manual';
  exposure: number; // 0 - 100
  gain?: number;
  focus?: number;
  brightness: number; // -50 to +50
  contrast: number; // 0 to 100
  iso: number;
  autoFocus: boolean;
  autoExposure?: boolean;
  connected: boolean;
  connectionQuality: 'Excellent' | 'Good' | 'Fair' | 'Poor';
  ipAddress: string;
  connectionType?: 'usb' | 'ip';
  hardwareId?: string;
}

export interface ProcessStep {
  id: string;
  label: string;
  status: 'completed' | 'active' | 'pending' | 'error';
  timestamp?: string;
}

export interface LogEntry {
  id: string;
  timestamp: string;
  message: string;
  level: 'info' | 'success' | 'warn' | 'error' | 'anomaly';
}

export interface DetectionMetrics {
  fps: number;
  inferenceTimeMs: number;
  framesProcessed: number;
  uptimeSeconds: number;
  avgConfidence: number;
  speciesCounts: Record<string, number>;
}
