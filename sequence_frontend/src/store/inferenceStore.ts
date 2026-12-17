import { create } from 'zustand';
import { SOPStep, SOPModel, MLSequenceItem } from '../types';

export interface Detection {
  id: number | string;
  name?: string;
  conf?: number;
  box?: [number, number, number, number];
  model?: string;
}

export interface MLWarning {
  step?: number;
  text?: string;
  note?: string;
}

export type SessionLifecycleStatus =
  | 'idle' | 'queued' | 'ready' | 'processing' | 'completed' | 'error' | 'stopped';
export type FrameStatus =
  | 'INSPECTING'
  | 'STEP IN PROGRESS'
  | 'OUT OF ORDER'
  | 'NORMAL'
  | 'ANOMALY'
  | 'UNCERTAIN';

export interface InferenceStats {
  [x: string]: any;
  session_id: string;
  status: SessionLifecycleStatus | FrameStatus | string;
  session_status?: SessionLifecycleStatus | string;
  ml_status?: FrameStatus | string | null;
  status_color?: string | null;
  frame: number;
  frame_index?: number;
  t?: number;
  total_frames: number;
  progress: number;
  fps: number;
  latency_ms?: { total?: number | null; [stage: string]: number | null | undefined };

  // SOP Sequence fields from sop_sequence 1.0.20 infer.py
  model?: string | null;
  model_frame?: boolean;
  frame_size?: [number, number] | number[];
  source_size?: [number, number] | number[];
  sequence: Array<MLSequenceItem | number>;
  order_done?: number[];
  in_progress?: number[];
  warnings?: MLWarning[];
  events?: any[];
  steps: SOPStep[];
  steps_done?: number;
  steps_total?: number;
  verdict: 'NORMAL' | 'ANOMALY' | 'UNCERTAIN' | null;
  anomalies?: string[];
  seconds?: number;
  final?: boolean;
  error?: string;
  cycle_state?: 'WAITING' | 'ACTIVE' | 'COMPLETED' | 'ABORTED' | string | null;
  cycle_reason?: string | null;
  sequence_index?: number | null;
  sequence_name?: string | null;
  saving_enabled?: boolean;

  // Video / Canvas telemetry
  detections: Detection[];
  video_width: number;
  video_height: number;
  original_filename: string | null;
}

export interface CompletedSequenceEntry {
  sequence_index: number;
  sequence_name: string;
  verdict: string;
  cycle_reason?: string;
  output_dir?: string | null;
  order_done?: number[];
  steps_done?: number;
  steps_total?: number;
  completed_at: string;
}

export interface CycleCounts {
  cycles: number;
  normal: number;
  anomaly: number;
  uncertain: number;
  aborted: number;
}

export interface CanvasVerdictStep {
  step: number;
  label: string;
  status: string;
  done_s?: number | null;
}

export interface CanvasVerdictData {
  sequence_name: string;
  verdict: string;
  order_done: number[];
  steps: CanvasVerdictStep[];
  steps_done: number;
  steps_total?: number;
  anomalies?: string[];
  output_dir?: string | null;
  created_at: number;
}

interface InferenceStoreState {
  stats: InferenceStats;
  sequenceHistory: CompletedSequenceEntry[];
  cycleCounts: CycleCounts | null;
  canvasVerdict: CanvasVerdictData | null;
  activeModel: string;
  availableModels: SOPModel[];
  isVideoLoading: boolean;
  isRecording: boolean;
  isModelModalOpen: boolean;
  triggerUploadFn: (() => void) | null;
  setActiveModel: (modelName: string) => void;
  setAvailableModels: (models: SOPModel[]) => void;
  setVideoLoading: (loading: boolean) => void;
  setIsRecording: (recording: boolean) => void;
  setIsModelModalOpen: (open: boolean) => void;
  setTriggerUploadFn: (fn: (() => void) | null) => void;
  setStats: (newStats: Partial<InferenceStats>) => void;
  replaceStats: (stats: InferenceStats) => void;
  resetStats: () => void;
  addCompletedSequence: (entry: CompletedSequenceEntry) => void;
  setSequenceHistory: (entries: CompletedSequenceEntry[]) => void;
  setCycleCounts: (counts: CycleCounts | null) => void;
  setCanvasVerdict: (verdict: CanvasVerdictData | null) => void;
  clearSequenceHistory: () => void;
}

const initialStats: InferenceStats = {
  session_id: '',
  status: 'idle',
  session_status: 'idle',
  ml_status: null,
  status_color: null,
  frame: 0,
  frame_index: 0,
  t: 0,
  total_frames: 0,
  progress: 0,
  fps: 0,
  latency_ms: {},

  model: '',
  sequence: [],
  order_done: [],
  in_progress: [],
  warnings: [],
  events: [],
  steps: [],
  steps_done: 0,
  steps_total: 0,
  verdict: null,
  anomalies: [],
  final: false,

  detections: [],
  video_width: 0,
  video_height: 0,
  original_filename: null,
};

export const useInferenceStore = create<InferenceStoreState>((set) => ({
  stats: initialStats,
  sequenceHistory: [],
  cycleCounts: null,
  canvasVerdict: null,
  activeModel: '',
  availableModels: [],
  isVideoLoading: false,
  isRecording: false,
  isModelModalOpen: false,
  triggerUploadFn: null,
  setActiveModel: (modelName) => set({ activeModel: modelName }),
  setAvailableModels: (models) => set({ availableModels: models }),
  setIsRecording: (recording) => set({ isRecording: recording }),
  setVideoLoading: (loading) => set({ isVideoLoading: loading }),
  setIsModelModalOpen: (open) => set({ isModelModalOpen: open }),
  setTriggerUploadFn: (fn) => set({ triggerUploadFn: fn }),
  setStats: (newStats) => set((state) => ({
    stats: {
      ...state.stats,
      ...newStats,
    },
  })),
  replaceStats: (stats) => set({ stats }),
  resetStats: () => set({ stats: initialStats, canvasVerdict: null }),
  addCompletedSequence: (entry) => set((state) => {
    const rest = state.sequenceHistory.filter((item) => item.sequence_index !== entry.sequence_index);
    return {
      sequenceHistory: [entry, ...rest].slice(0, 50),
    };
  }),
  setSequenceHistory: (entries) => set({ sequenceHistory: Array.isArray(entries) ? entries.slice(0, 50) : [] }),
  setCycleCounts: (counts) => set({ cycleCounts: counts }),
  setCanvasVerdict: (canvasVerdict) => set({ canvasVerdict }),
  clearSequenceHistory: () => set({ sequenceHistory: [], cycleCounts: null, canvasVerdict: null }),
}));
