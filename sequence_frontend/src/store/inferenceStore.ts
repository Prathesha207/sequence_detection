import { create } from 'zustand';
import { SOPStep, SOPModel, MLSequenceItem } from '../types';

export interface Detection {
  id: number | string;
  name?: string;
  conf?: number;
  box?: [number, number, number, number];
  model?: string;
}

export interface MLStatusBar {
  status: string;
  color?: string;
  model?: string;
  steps_done?: number;
  steps_total?: number;
  order_done?: number[];
  text?: string;
}

export type SessionLifecycleStatus =
  | 'idle' | 'queued' | 'processing' | 'completed' | 'error' | 'stopped';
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
  state?: string;
  status_color?: string | null;
  status_bar?: MLStatusBar | null;
  frame: number;
  t?: number;
  total_frames: number;
  progress: number;
  fps: number;
  frame_ms?: number;
  stage_ms?: Record<string, number>;

  // SOP Sequence fields passed directly from sop_sequence 1.0.7
  model?: string | null;
  sequence: Array<MLSequenceItem | number>;
  order_done?: number[];
  steps: SOPStep[];
  steps_done?: number;
  steps_total?: number;
  doing?: number[];
  taken?: number[];
  taken_back?: number[];
  pending?: Record<string, number>;
  warnings?: Record<string, string>;
  events?: any[];
  verdict: 'NORMAL' | 'ANOMALY' | 'UNCERTAIN' | null;
  anomalies?: string[];
  seconds?: number;
  final?: boolean;
  error?: string;

  // Video / Canvas telemetry
  detections: Detection[];
  video_width: number;
  video_height: number;
  original_filename: string | null;
}

interface InferenceStoreState {
  stats: InferenceStats;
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
}

const initialStats: InferenceStats = {
  session_id: '',
  status: 'idle',
  state: 'IDLE',
  status_color: null,
  status_bar: null,
  frame: 0,
  t: 0,
  total_frames: 0,
  progress: 0,
  fps: 0,
  frame_ms: 0,
  stage_ms: {},

  model: '',
  sequence: [],
  order_done: [],
  steps: [],
  steps_done: 0,
  steps_total: 0,
  doing: [],
  taken: [],
  taken_back: [],
  pending: {},
  warnings: {},
  events: [],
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
  resetStats: () => set({ stats: initialStats }),
}));
