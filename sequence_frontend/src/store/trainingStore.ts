import { create } from 'zustand';
import axios from 'axios';
import { getApiBaseUrl } from '../lib/api';
import {
  TrainingStepItem,
  TrainingHyperparams,
  TrainingJobState,
  TrainingRunSummary,
  TrainingVideoMetadata,
  DetectionSetupStatus,
  TrainingRoi,
} from '../types/trainingTypes';

export type TrainingViewTab = 'monitor' | 'dataset' | 'history';

interface TrainingStoreState {
  appMode: 'inference' | 'training';
  setAppMode: (mode: 'inference' | 'training') => void;

  activeTab: TrainingViewTab;
  setActiveTab: (tab: TrainingViewTab) => void;

  hyperparams: TrainingHyperparams;
  setHyperparams: (params: Partial<TrainingHyperparams>) => void;
  setRoi: (roi: TrainingRoi | null) => void;

  steps: TrainingStepItem[];
  setSteps: (steps: TrainingStepItem[]) => void;

  selectedDatasetVideo: string | null;
  selectedDatasetVideoName: string | null;
  selectedDatasetVideoPath: string | null;
  selectedDatasetFile: File | null;
  videoMetadata: TrainingVideoMetadata | null;
  lastError: string | null;
  setSelectedDatasetVideo: (
    url: string | null,
    name: string | null,
    videoPath?: string | null,
    fileObj?: File | null
  ) => void;
  setVideoMetadata: (meta: TrainingVideoMetadata | null) => void;

  job: TrainingJobState;
  detectionSetup: DetectionSetupStatus | null;
  history: TrainingRunSummary[];
  defaultOutputDir: string;
  savedOutputDir: string;
  workspaceDir: string;
  saveCameraInference: boolean;
  saveOfflineInference: boolean;
  storagePaths: {
    training_dir?: string;
    camera_inference_dir?: string;
    offline_inference_dir?: string;
    recordings_dir?: string;
  };

  isStarting: boolean;
  isStopping: boolean;

  fetchTrainingConfig: () => Promise<void>;
  saveOutputFolder: (folderPath: string) => Promise<{ ok: boolean; error?: string; workspace_dir?: string }>;
  saveStoragePrefs: (prefs: { save_camera_inference?: boolean; save_offline_inference?: boolean }) => Promise<boolean>;
  startTraining: () => Promise<boolean>;
  stopTraining: () => Promise<boolean>;
  fetchStatus: () => Promise<void>;
  fetchHistory: () => Promise<void>;
  deployModel: (jobId: string) => Promise<{ success: boolean; message: string }>;
  resetJob: () => void;
}

const defaultHyperparams: TrainingHyperparams = {
  model_name: '',
  prompt: '',
  output_dir: '',
  roi: null,
};

const initialJobState: TrainingJobState = {
  job_id: '',
  status: 'idle',
  current_epoch: 0,
  total_epochs: 0,
  progress_percent: 0,
  train_loss: 0,
  accuracy: null,
  eta_seconds: 0,
  elapsed_seconds: 0,
  logs: ['[System] Training Studio initialized. Ready to train.'],
  steps: [],
  selected_video: null,
  model_name: '',
  created_at: new Date().toISOString(),
};

async function ensureVideoUploaded(
  get: () => TrainingStoreState,
  set: (partial: Partial<TrainingStoreState>) => void
): Promise<string | null> {
  const { selectedDatasetVideoPath, selectedDatasetFile } = get();
  if (selectedDatasetVideoPath) return selectedDatasetVideoPath;
  if (!selectedDatasetFile) return null;
  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  formData.append('file', selectedDatasetFile);
  const upRes = await axios.post(`${baseUrl}/training/upload-video`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  if (upRes.data?.video_path) {
    const resolved = upRes.data.video_path as string;
    set({ selectedDatasetVideoPath: resolved });
    return resolved;
  }
  return null;
}

const APP_MODE_KEY = 'sequence_app_mode';
const TRAINING_TAB_KEY = 'sequence_training_tab';
const TRAINING_JOB_ID_KEY = 'sequence_training_job_id';
const TRAINING_FORM_KEY = 'sequence_training_form';

function readSessionValue(key: string): string | null {
  try {
    return typeof window !== 'undefined' ? sessionStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function writeSessionValue(key: string, value: string | null): void {
  try {
    if (typeof window === 'undefined') return;
    if (value == null || value === '') {
      sessionStorage.removeItem(key);
    } else {
      sessionStorage.setItem(key, value);
    }
  } catch { }
}

function loadSavedAppMode(): 'inference' | 'training' {
  const saved = readSessionValue(APP_MODE_KEY);
  return saved === 'inference' ? 'inference' : 'training';
}

function loadSavedTrainingTab(): TrainingViewTab {
  const saved = readSessionValue(TRAINING_TAB_KEY);
  return saved === 'dataset' || saved === 'history' ? saved : 'monitor';
}

interface PersistedTrainingForm {
  hyperparams?: Partial<TrainingHyperparams>;
  selectedDatasetVideo?: string | null;
  selectedDatasetVideoName?: string | null;
  selectedDatasetVideoPath?: string | null;
  videoMetadata?: TrainingVideoMetadata | null;
}

function loadSavedTrainingForm(): PersistedTrainingForm {
  const raw = readSessionValue(TRAINING_FORM_KEY);
  if (!raw) return {};
  try {
    return (JSON.parse(raw) as PersistedTrainingForm) || {};
  } catch {
    return {};
  }
}

function persistTrainingForm(state: TrainingStoreState): void {
  // Blob URLs become invalid after Ctrl+R; only keep HTTP/backend URLs across refresh
  const videoUrl =
    state.selectedDatasetVideo && !state.selectedDatasetVideo.startsWith('blob:')
      ? state.selectedDatasetVideo
      : null;
  const payload: PersistedTrainingForm = {
    hyperparams: state.hyperparams,
    selectedDatasetVideo: videoUrl,
    selectedDatasetVideoName: videoUrl ? state.selectedDatasetVideoName : null,
    selectedDatasetVideoPath: videoUrl ? state.selectedDatasetVideoPath : null,
    videoMetadata: videoUrl ? state.videoMetadata : null,
  };
  writeSessionValue(TRAINING_FORM_KEY, JSON.stringify(payload));
}

const _savedTrainingForm = loadSavedTrainingForm();

export const useTrainingStore = create<TrainingStoreState>((set, get) => ({
  appMode: loadSavedAppMode(),
  setAppMode: (mode) => {
    writeSessionValue(APP_MODE_KEY, mode);
    set({ appMode: mode });
  },

  activeTab: loadSavedTrainingTab(),
  setActiveTab: (tab) => {
    writeSessionValue(TRAINING_TAB_KEY, tab);
    set({ activeTab: tab });
  },

  hyperparams: { ...defaultHyperparams, ...(_savedTrainingForm.hyperparams || {}) },
  setHyperparams: (params) =>
    set((state) => {
      const next = { ...state, hyperparams: { ...state.hyperparams, ...params } };
      persistTrainingForm(next);
      return { hyperparams: next.hyperparams };
    }),
  setRoi: (roi) =>
    set((state) => {
      const next = { ...state, hyperparams: { ...state.hyperparams, roi } };
      persistTrainingForm(next);
      return { hyperparams: next.hyperparams };
    }),

  steps: [],
  setSteps: (steps) => set({ steps }),

  selectedDatasetVideo: _savedTrainingForm.selectedDatasetVideo ?? null,
  selectedDatasetVideoName: _savedTrainingForm.selectedDatasetVideoName ?? null,
  selectedDatasetVideoPath: _savedTrainingForm.selectedDatasetVideoPath ?? null,
  selectedDatasetFile: null,
  videoMetadata: _savedTrainingForm.videoMetadata ?? null,
  lastError: null,
  setSelectedDatasetVideo: (url, name, videoPath = null, fileObj = null) =>
    set((state) => {
      const patch = {
        selectedDatasetVideo: url,
        selectedDatasetVideoName: name,
        selectedDatasetVideoPath: url ? videoPath : null,
        selectedDatasetFile: url ? fileObj : null,
        videoMetadata: url ? state.videoMetadata : null,
        hyperparams: { ...state.hyperparams, roi: null },
        lastError: null,
      };
      persistTrainingForm({ ...state, ...patch });
      return patch;
    }),
  setVideoMetadata: (meta) =>
    set((state) => {
      persistTrainingForm({ ...state, videoMetadata: meta });
      return { videoMetadata: meta };
    }),

  job: initialJobState,
  detectionSetup: null,
  history: [],
  defaultOutputDir: '',
  savedOutputDir: '',
  workspaceDir: '',
  saveCameraInference: true,
  saveOfflineInference: true,
  storagePaths: {},
  isStarting: false,
  isStopping: false,

  fetchTrainingConfig: async () => {
    try {
      const baseUrl = getApiBaseUrl();
      const res = await axios.get(`${baseUrl}/training/config`);
      if (res.data) {
        const saved = res.data.saved_output_dir || '';
        const setup: DetectionSetupStatus | null = res.data.detection_setup || null;
        set((state) => ({
          defaultOutputDir: res.data.default_output_dir || '',
          savedOutputDir: saved,
          workspaceDir: res.data.workspace_dir || '',
          saveCameraInference: typeof res.data.save_camera_inference === 'boolean' ? res.data.save_camera_inference : state.saveCameraInference,
          saveOfflineInference: typeof res.data.save_offline_inference === 'boolean' ? res.data.save_offline_inference : state.saveOfflineInference,
          storagePaths: res.data.storage_paths || state.storagePaths,
          detectionSetup: setup,
          hyperparams: {
            ...state.hyperparams,
            output_dir: state.hyperparams.output_dir || saved,
          },
        }));
      }
    } catch {
      // Ignore if backend is offline
    }
  },

  saveOutputFolder: async (folderPath: string) => {
    try {
      const baseUrl = getApiBaseUrl();
      const res = await axios.post(`${baseUrl}/training/output-folder`, {
        output_dir: folderPath.trim(),
      });
      if (res.data?.ok) {
        const saved = res.data.saved_output_dir ?? folderPath.trim();
        const ws = res.data.workspace_dir || '';
        set((state) => ({
          savedOutputDir: saved,
          workspaceDir: ws,
          storagePaths: res.data.storage_paths || state.storagePaths,
          hyperparams: {
            ...state.hyperparams,
            output_dir: saved,
          },
        }));
        return { ok: true, workspace_dir: ws };
      }
      return { ok: false, error: res.data?.error || 'Could not save output folder' };
    } catch (err: any) {
      return {
        ok: false,
        error: err?.response?.data?.detail || err?.message || 'Failed to save output folder',
      };
    }
  },

  saveStoragePrefs: async (prefs) => {
    try {
      const baseUrl = getApiBaseUrl();
      const res = await axios.post(`${baseUrl}/training/output-folder`, prefs);
      if (res.data?.ok) {
        set((state) => ({
          saveCameraInference:
            typeof res.data.save_camera_inference === 'boolean'
              ? res.data.save_camera_inference
              : (prefs.save_camera_inference ?? state.saveCameraInference),
          saveOfflineInference:
            typeof res.data.save_offline_inference === 'boolean'
              ? res.data.save_offline_inference
              : (prefs.save_offline_inference ?? state.saveOfflineInference),
          storagePaths: res.data.storage_paths || state.storagePaths,
        }));
        return true;
      }
      return false;
    } catch {
      return false;
    }
  },

  resetJob: () => {
    writeSessionValue(TRAINING_JOB_ID_KEY, null);
    set({ job: initialJobState, steps: [], lastError: null });
    const baseUrl = getApiBaseUrl();
    axios.post(`${baseUrl}/training/reset`).catch(() => {
      // Backend may be offline or already idle
    });
  },

  startTraining: async () => {
    const { hyperparams, selectedDatasetVideoName } = get();
    set({ isStarting: true, lastError: null });
    try {
      const baseUrl = getApiBaseUrl();
      const resolvedVideoPath = await ensureVideoUploaded(get, set);

      const payload: Record<string, unknown> = {
        model_name: hyperparams.model_name.trim(),
        prompt: hyperparams.prompt.trim(),
        output_dir: hyperparams.output_dir.trim(),
        dataset_video_name: selectedDatasetVideoName,
        video_path: resolvedVideoPath,
      };
      if (hyperparams.roi) {
        payload.roi = hyperparams.roi;
      }

      const res = await axios.post(`${baseUrl}/training/start`, payload);
      if (res.data && res.data.job) {
        writeSessionValue(TRAINING_JOB_ID_KEY, res.data.job.job_id || null);
        const usedOut = hyperparams.output_dir.trim();
        set((state) => ({
          job: res.data.job,
          steps: Array.isArray(res.data.job.steps) ? res.data.job.steps : [],
          savedOutputDir: usedOut || state.savedOutputDir,
          activeTab: 'monitor',
          isStarting: false,
          lastError: null,
        }));
        return true;
      }
    } catch (err: any) {
      const msg =
        err?.response?.data?.detail ||
        err?.response?.data?.message ||
        err?.message ||
        'Failed to start training pipeline';
      console.error('Failed to start training:', err);
      set({ lastError: msg });
    } finally {
      set({ isStarting: false });
    }
    return false;
  },

  stopTraining: async () => {
    const { job } = get();
    set({ isStopping: true });
    try {
      const baseUrl = getApiBaseUrl();
      const res = await axios.post(`${baseUrl}/training/stop`, { job_id: job.job_id || '' });
      const stoppedJob =
        res.data?.job && typeof res.data.job === 'object' && res.data.job.status
          ? { ...res.data.job, status: 'stopped' as const, eta_seconds: 0 }
          : { ...job, status: 'stopped' as const, eta_seconds: 0 };
      set({ job: stoppedJob, isStopping: false });
      return true;
    } catch (err) {
      console.error('Failed to stop training:', err);
    } finally {
      set({ isStopping: false });
    }
    return false;
  },

  fetchStatus: async () => {
    const { job, isStopping } = get();
    if (isStopping) return;
    try {
      const baseUrl = getApiBaseUrl();
      const targetJobId = job.job_id || readSessionValue(TRAINING_JOB_ID_KEY) || '';
      const url = targetJobId
        ? `${baseUrl}/training/status?job_id=${encodeURIComponent(targetJobId)}`
        : `${baseUrl}/training/status`;
      const res = await axios.get(url);
      const latest = get();
      if (latest.isStopping || latest.job.status === 'stopped') return;
      if (res.data && res.data.job) {
        const fetchedJob = res.data.job;
        if (fetchedJob.job_id) {
          writeSessionValue(TRAINING_JOB_ID_KEY, fetchedJob.job_id);
        }
        set((state) => ({
          job: fetchedJob,
          steps: Array.isArray(fetchedJob.steps) ? fetchedJob.steps : state.steps,
        }));
      }
    } catch {
      // Backend may be offline or starting up
    }
  },

  fetchHistory: async () => {
    try {
      const baseUrl = getApiBaseUrl();
      const res = await axios.get(`${baseUrl}/training/history`);
      if (Array.isArray(res.data)) {
        set({ history: res.data });
      }
    } catch {
      // Ignore
    }
  },

  deployModel: async (jobId: string) => {
    try {
      const baseUrl = getApiBaseUrl();
      const res = await axios.post(`${baseUrl}/training/deploy`, { job_id: jobId });
      return { success: true, message: res.data?.message || 'Model deployed successfully' };
    } catch (err: any) {
      return { success: false, message: err?.response?.data?.detail || 'Failed to deploy model' };
    }
  },
}));
