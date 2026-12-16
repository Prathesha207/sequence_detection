import React, { useState, useEffect, useCallback, useRef } from 'react';
import { CameraConfig } from '../types';
import {
  Camera,
  Check,
  Cpu,
  Wifi,
  Loader2,
  Usb,
  RefreshCw,
  Trash2,
  AlertCircle,
  Radio,
  Lock,
  FolderOpen,
  Save,
} from 'lucide-react';

import { Modal, Button } from './ui';
import { cameraService, type CameraData } from './service/cameraService';
import { FolderBrowserModal } from './training/FolderBrowserModal';
import { useTrainingStore } from '../store/trainingStore';

interface CameraSettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  config: CameraConfig;
  isRecording?: boolean;
  onSaveConfig: (newConfig: CameraConfig) => void;
  onReconnect: (configToConnect?: CameraConfig) => Promise<void> | void;
}

interface SavedCameraRow {
  id: number;
  name: string;
  ip_address: string;
  resolution?: string;
  fps?: number;
  is_enabled?: boolean;
  control_mode?: 'auto' | 'manual';
  exposure?: number;
  gain?: number;
  focus?: number;
  brightness?: number;
  contrast?: number;
  auto_exposure?: boolean;
  auto_focus?: boolean;
  recording_format?: string;
  rotation_angle?: number;
}

interface HwDevice {
  mxid: string;
  name: string;
  ip_or_id: string;
  is_usb: boolean;
}

const isUsbAddress = (ip?: string) => !ip || ip.toLowerCase().includes('usb') || /^[0-9a-f-]{8,}$/i.test(ip || '');

export const CameraSettingsModal: React.FC<CameraSettingsModalProps> = ({
  isOpen,
  onClose,
  config,
  isRecording = false,
  onSaveConfig,
  onReconnect,
}) => {
  const [localConfig, setLocalConfig] = useState<CameraConfig>({
    ...config,
    focus: (typeof config?.focus === 'number' && config.focus > 0) ? config.focus : 120,
  });
  const [activeTab, setActiveTab] = useState<'stream' | 'image' | 'oak'>('stream');

  const [savedCameras, setSavedCameras] = useState<SavedCameraRow[]>([]);
  const [, setHwDevices] = useState<HwDevice[]>([]);
  const [isScanning, setIsScanning] = useState(false);
  const [isLoadingList, setIsLoadingList] = useState(false);

  const [connectingId, setConnectingId] = useState<number | 'new' | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [activeCameraId, setActiveCameraId] = useState<number | null>(null);

  // Error tracking for user visibility
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [errorCameraId, setErrorCameraId] = useState<number | null>(null);

  // New Camera Form state
  const [newName, setNewName] = useState('');
  const [newType, setNewType] = useState<'usb' | 'ip'>('usb');
  const [newIp, setNewIp] = useState('');
  const [detectedUsb, setDetectedUsb] = useState<HwDevice | null>(null);
  const [isFolderBrowserOpen, setIsFolderBrowserOpen] = useState(false);

  const savedOutputDir = useTrainingStore((s) => s.savedOutputDir);
  const defaultOutputDir = useTrainingStore((s) => s.defaultOutputDir);
  const saveCameraInference = useTrainingStore((s) => s.saveCameraInference);
  const saveOfflineInference = useTrainingStore((s) => s.saveOfflineInference);
  const storagePaths = useTrainingStore((s) => s.storagePaths);
  const fetchTrainingConfig = useTrainingStore((s) => s.fetchTrainingConfig);
  const saveOutputFolder = useTrainingStore((s) => s.saveOutputFolder);
  const saveStoragePrefs = useTrainingStore((s) => s.saveStoragePrefs);

  const onReconnectRef = useRef(onReconnect);
  onReconnectRef.current = onReconnect;

  // Load saved cameras + hardware scan & hydrate localConfig with saved DB values
  const refreshAll = useCallback(async () => {
    setIsLoadingList(true);
    try {
      const cameras = await cameraService.checkCamera().catch(() => []);
      if (Array.isArray(cameras)) {
        setSavedCameras(cameras);
        // Find matching camera in DB
        const targetId = config?.id;
        const matched = (targetId ? cameras.find((c: any) => c.id === targetId) : null) || cameras.find((c: any) => c.is_enabled) || cameras[0];
        if (matched) {
          setLocalConfig((prev) => ({
            ...prev,
            id: matched.id,
            sourceName: matched.name || prev.sourceName,
            ipAddress: matched.ip_address || prev.ipAddress,
            resolution: (matched.resolution as any) || prev.resolution || '1920x1080',
            targetFps: matched.fps || prev.targetFps || 30,
            rotationAngle: matched.rotation_angle ?? prev.rotationAngle ?? 0,
            controlMode: matched.control_mode || prev.controlMode || 'manual',
            exposure: typeof matched.exposure === 'number' ? matched.exposure : (prev.exposure ?? 16),
            gain: typeof matched.gain === 'number' ? matched.gain : (prev.gain ?? 400),
            iso: typeof matched.gain === 'number' ? matched.gain : (prev.iso ?? 400),
            focus: typeof matched.focus === 'number' && matched.focus > 0 ? matched.focus : (prev.focus && prev.focus > 0 ? prev.focus : 120),
            brightness: typeof matched.brightness === 'number' ? matched.brightness : (prev.brightness ?? 0),
            contrast: typeof matched.contrast === 'number' ? matched.contrast : (prev.contrast ?? 50),
            autoFocus: typeof matched.auto_focus === 'boolean' ? matched.auto_focus : false,
            autoExposure: typeof matched.auto_exposure === 'boolean' ? matched.auto_exposure : false,
            recordingFormat: matched.recording_format || prev.recordingFormat || 'MP4',
          }));
          if (matched.id) {
            setActiveCameraId(matched.id);
          }
        }
      }
    } finally {
      setIsLoadingList(false);
    }
  }, [config?.id]);

  const scanUsbDevices = useCallback(async () => {
    setIsScanning(true);
    try {
      const devices = await cameraService.getAvailableDevices().catch(() => []);
      const list: HwDevice[] = Array.isArray(devices) ? devices : [];
      setHwDevices(list);
      const usb = list.find((d) => d.is_usb) || null;
      const net = list.find((d) => !d.is_usb) || null;
      setDetectedUsb(usb);
      if (!usb && net) {
        setNewType('ip');
        if (!newIp.trim()) setNewIp(net.ip_or_id || net.name);
        if (!newName.trim()) setNewName(net.name || `OAK IP Camera (${net.ip_or_id})`);
      }
      return usb || net;
    } finally {
      setIsScanning(false);
    }
  }, [newIp, newName]);

  const isDeviceAlreadyConfigured = (dev?: HwDevice | null, ipStr?: string) => {
    const target = (ipStr || dev?.ip_or_id || dev?.mxid || dev?.name || '').trim().toLowerCase();
    if (!target) return false;
    return savedCameras.some((c) => {
      const cIp = (c.ip_address || '').trim().toLowerCase();
      const cName = (c.name || '').trim().toLowerCase();
      return (
        (cIp && (cIp === target || target.includes(cIp) || cIp.includes(target))) ||
        (cName && (cName === target || target.includes(cName) || cName.includes(target)))
      );
    });
  };

  useEffect(() => {
    if (!isOpen) {
      setNewName('');
      setNewIp('');
      setDetectedUsb(null);
      setErrorMessage(null);
      setErrorCameraId(null);
      return;
    }
    setLocalConfig({
      ...config,
      targetFps: config.targetFps || 30,
      focus: (typeof config.focus === 'number' && config.focus > 0) ? config.focus : 120,
    });
    if (config.connected && config.id) {
      setActiveCameraId(typeof config.id === 'number' ? config.id : parseInt(String(config.id), 10) || null);
    } else {
      setActiveCameraId(null);
    }
    refreshAll();
    scanUsbDevices();
    void fetchTrainingConfig();
  }, [isOpen, config.connected, config.id, refreshAll, scanUsbDevices, fetchTrainingConfig, config]);

  // Connect to a SAVED camera row
  const handleConnectSaved = async (row: SavedCameraRow) => {

    setConnectingId(row.id);
    setErrorMessage(null);
    setErrorCameraId(null);
    const updated: CameraConfig = {
      ...localConfig,
      id: row.id,
      sourceName: row.name,
      ipAddress: row.ip_address,
      resolution: (row.resolution as any) || localConfig.resolution || '1920x1080',
      targetFps: row.fps || localConfig.targetFps || 30,
      controlMode: row.control_mode || localConfig.controlMode || 'manual',
      exposure: typeof row.exposure === 'number' ? row.exposure : (localConfig.exposure ?? 16),
      gain: typeof row.gain === 'number' ? row.gain : (localConfig.gain ?? 400),
      iso: typeof row.gain === 'number' ? row.gain : (localConfig.iso ?? 400),
      focus: typeof row.focus === 'number' && row.focus > 0 ? row.focus : ((localConfig.focus && localConfig.focus > 0) ? localConfig.focus : 120),
      brightness: typeof row.brightness === 'number' ? row.brightness : (localConfig.brightness ?? 0),
      contrast: typeof row.contrast === 'number' ? row.contrast : (localConfig.contrast ?? 50),
      autoFocus: typeof row.auto_focus === 'boolean' ? row.auto_focus : false,
      autoExposure: typeof row.auto_exposure === 'boolean' ? row.auto_exposure : false,
      connected: true,
    };
    setLocalConfig(updated);
    try {
      await onReconnectRef.current(updated);
      setActiveCameraId(row.id);
      setErrorMessage(null);
      setErrorCameraId(null);
    } catch (err: any) {
      setActiveCameraId(null);
      setErrorCameraId(row.id);
      setErrorMessage(err?.message || 'Failed to connect to camera device');
    } finally {
      setConnectingId(null);
    }
  };

  // Direct one-click delete without confirm popup
  const handleDelete = async (row: SavedCameraRow) => {

    setDeletingId(row.id);
    try {
      await cameraService.deleteCamera(row.id);
      setSavedCameras((prev) => prev.filter((c) => c.id !== row.id));
      if (activeCameraId === row.id) {
        setActiveCameraId(null);
        try { await cameraService.stopStream(); } catch {}
        try { await cameraService.stop(); } catch {}
      }
      if (errorCameraId === row.id) {
        setErrorCameraId(null);
        setErrorMessage(null);
      }
    } catch (e) {
      console.error('Failed to delete camera:', e);
    } finally {
      setDeletingId(null);
    }
  };

  // Detect USB device
  const handleDetectUsb = async () => {

    setErrorMessage(null);
    const usb = await scanUsbDevices();
    if (usb && !newName.trim()) {
      setNewName(usb.name || 'Luxonis OAK-D Pro (USB 3.0)');
    }
  };

  // Create + connect new camera
  const handleAddAndConnect = async () => {
    const ipAddress = newType === 'usb' ? (detectedUsb?.ip_or_id || 'usb') : newIp.trim();
    const name = newName.trim() || (newType === 'usb' ? (detectedUsb?.name || 'USB OAK Camera') : `IP Camera (${newIp.trim()})`);

    if (newType === 'ip' && !newIp.trim()) {
      setErrorMessage('Please enter a valid IP address or hostname');
      return;
    }


    setConnectingId('new');
    setErrorMessage(null);
    setErrorCameraId(null);
    try {
      const payload: CameraData = {
        name,
        ip_address: ipAddress,
        resolution: localConfig.resolution || '1920x1080',
        fps: localConfig.targetFps || 30,
        control_mode: 'auto',
      };
      const saved = await cameraService.createCamera(payload);
      const updated: CameraConfig = {
        ...localConfig,
        id: saved?.id,
        sourceName: name,
        ipAddress,
        connected: true,
      };
      setLocalConfig(updated);
      await onReconnectRef.current(updated);
      setActiveCameraId(saved?.id ?? null);
      await refreshAll();
      setNewName('');
      setNewIp('');
      setErrorMessage(null);
    } catch (err: any) {
      setActiveCameraId(null);
      setErrorMessage(err?.message || 'Failed to connect to camera device');
    } finally {
      setConnectingId(null);
    }
  };

  const handleSave = () => {
    if (isRecording) return;

    const finalConfig: CameraConfig = {
      ...localConfig,
      focus: (typeof localConfig.focus === 'number' && localConfig.focus > 0) ? localConfig.focus : 120,
    };
    onSaveConfig(finalConfig);
    onClose();
  };

  const getSliderStyle = (val: number, min: number, max: number) => {
    const pct = Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
    return {
      background: `linear-gradient(to right, var(--accent-pond) 0%, var(--accent-pond) ${pct}%, var(--border-color) ${pct}%, var(--border-color) 100%)`,
      accentColor: 'var(--accent-pond)',
    };
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      maxWidth="lg"
      icon={<Camera className="w-4 h-4 text-[var(--accent-pond)]" />}
      title="Camera & Stream Settings"
      description="Manage connected cameras and video pipeline"
      footer={
        <>
          <Button variant="ghost" size="sm" onClick={onClose} className="h-7 text-xs">
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={handleSave}
            disabled={isRecording}
            icon={<Check className="w-3.5 h-3.5" />}
            className="h-7 text-xs"
          >
            Apply Changes
          </Button>
        </>
      }
    >
      {/* Recording Lock Notice */}
      {isRecording && (
        <div className="mb-2.5 px-3 py-2 rounded-xl bg-amber-500/10 border border-amber-500/30 flex items-center gap-2 text-xs text-amber-700 dark:text-amber-300">
          <Lock className="w-4 h-4 shrink-0 text-amber-500" />
          <span className="leading-snug font-medium">
            Recording in progress. Camera controls and connection settings are locked to prevent recording disruption.
          </span>
        </div>
      )}
      {/* Tab Switcher: Compact */}
      <div className="flex border-b border-[var(--border-color)] pb-1.5 mb-3 -mt-1 shrink-0">
        {(['stream', 'image', 'oak'] as const).map((tab) => (
          <button
            key={tab}
            onClick={() => {
          
              setActiveTab(tab);
            }}
            className={`pb-1 px-2.5 text-xs font-bold border-b-2 transition-all cursor-pointer ${activeTab === tab
              ? 'border-[var(--accent-pond)] text-[var(--accent-pond)]'
              : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
          >
            {tab === 'stream' ? 'Cameras & Connection' : tab === 'image' ? 'Image Adjustments' : 'OAK DepthAI VPU'}
          </button>
        ))}
      </div>

      {/* Main Container: Compact, single smooth scroll handled by parent modal */}
      <div className="space-y-2.5">
        {activeTab === 'stream' && (
          <>
            {/* ── 1. STREAM OUTPUT PROFILE (Resolution & Frame Count) ── */}
            <div className="p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {/* Resolution */}
                <div className="space-y-1">
                  <div className="text-[10px] font-bold text-[var(--text-secondary)]">Resolution</div>
                  <div className="inline-flex items-center gap-1 p-0.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] w-full">
                    {(['1920x1080', '1280x720'] as const).map((res) => {
                      const isSelected = localConfig.resolution === res;
                      return (
                        <button
                          key={res}
                          type="button"
                          disabled={isRecording}
                          onClick={() => {
                        
                            setLocalConfig({ ...localConfig, resolution: res });
                          }}
                          className={`flex-1 py-1 px-2 rounded-md text-[11px] font-bold transition-all cursor-pointer text-center whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed ${isSelected
                            ? 'bg-[var(--accent-pond)] text-white shadow-xs'
                            : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                            }`}
                        >
                          {res === '1920x1080' ? '1080p FHD' : '720p HD'}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Frame Count Slider (up to 60 FPS) */}
                <div className="space-y-1 flex flex-col justify-between">
                  <div className="flex items-center justify-between text-[10px] font-bold text-[var(--text-secondary)]">
                    <span>Frame Count</span>
                    <span className="font-mono font-bold text-[var(--accent-pond)] px-1.5 py-0.2 rounded bg-[var(--bg-card)] border border-[var(--border-color)]">
                      {localConfig.targetFps} FPS
                    </span>
                  </div>
                  <div className="h-[27px] flex items-center px-2 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)]">
                    <input
                      type="range"
                      min={1}
                      max={60}
                      step={1}
                      disabled={isRecording}
                      value={localConfig.targetFps}
                      onChange={(e) => setLocalConfig({ ...localConfig, targetFps: parseInt(e.target.value, 10) })}
                      style={getSliderStyle(localConfig.targetFps, 1, 60)}
                      className="w-full h-1.5 rounded cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                    />
                  </div>
                </div>

                {/* Recording Video Format */}
                <div className="sm:col-span-2 space-y-1 pt-1.5 border-t border-[var(--border-color)]/60">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-bold text-[var(--text-secondary)]">Recording Video Format</span>
                    <span className="text-[10px] font-semibold text-[var(--accent-pond)]">
                      {(localConfig.recordingFormat || 'MP4') === 'MP4' 
                        ? 'MP4 container • H.264 web/universal codec'
                        : (localConfig.recordingFormat || 'MP4') === 'AVI'
                          ? 'AVI container • MJPEG analytical codec'
                          : 'MKV container • FFV1 lossless codec'}
                    </span>
                  </div>
                  <div className="inline-flex items-center gap-1 p-0.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] w-full">
                    {([
                      { id: 'MP4', label: 'MP4 (H.264)' },
                      { id: 'AVI', label: 'AVI (MJPEG)' },
                      { id: 'FFV1', label: 'MKV (FFV1)' },
                    ] as const).map((fmt) => {
                      const isSelected = (localConfig.recordingFormat || 'MP4') === fmt.id;
                      return (
                        <button
                          key={fmt.id}
                          type="button"
                          disabled={isRecording}
                          onClick={() => {
                        
                            setLocalConfig({ ...localConfig, recordingFormat: fmt.id });
                          }}
                          className={`flex-1 py-1 px-2 rounded-md text-[11px] font-bold transition-all cursor-pointer text-center whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed ${isSelected
                            ? 'bg-[var(--accent-pond)] text-white shadow-xs'
                            : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                            }`}
                        >
                          {fmt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Output Storage & Auto-Save Controls */}
                <div className="sm:col-span-2 space-y-2 pt-2 border-t border-[var(--border-color)]/60">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <Save className="w-3 h-3 text-[var(--accent-pond)]" />
                      <span className="text-[10px] font-bold text-[var(--text-secondary)]">
                        Output Folder (Training, Inference &amp; Recordings)
                      </span>
                    </div>
                    <button
                      type="button"
                      disabled={isRecording}
                      onClick={() => setIsFolderBrowserOpen(true)}
                      className="px-2 py-0.5 rounded-md border border-[var(--border-color)] bg-[var(--bg-card)] text-[10px] font-bold text-[var(--accent-pond)] hover:border-[var(--accent-pond)] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                    >
                      <FolderOpen className="w-3 h-3" />
                      Browse
                    </button>
                  </div>
                  <div className="px-2.5 py-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[10px] font-mono text-[var(--text-primary)] truncate" title={savedOutputDir || defaultOutputDir || ''}>
                    {savedOutputDir || defaultOutputDir || 'Default App Folder'}
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      disabled={isRecording}
                      onClick={() => void saveStoragePrefs({ save_camera_inference: !saveCameraInference })}
                      className={`px-2.5 py-1.5 rounded-lg border text-left transition-all cursor-pointer disabled:opacity-50 ${saveCameraInference
                        ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-700 dark:text-emerald-300'
                        : 'bg-[var(--bg-card)] border-[var(--border-color)] text-[var(--text-muted)]'
                        }`}
                    >
                      <div className="flex items-center justify-between text-[10px] font-bold">
                        <span>Camera Sequence Save</span>
                        <span>{saveCameraInference ? 'SAVE' : "DON'T SAVE"}</span>
                      </div>
                      <div className="text-[9px] opacity-80 truncate">
                        raw + annotated per sequence_001, 002...
                      </div>
                    </button>

                    <button
                      type="button"
                      disabled={isRecording}
                      onClick={() => void saveStoragePrefs({ save_offline_inference: !saveOfflineInference })}
                      className={`px-2.5 py-1.5 rounded-lg border text-left transition-all cursor-pointer disabled:opacity-50 ${saveOfflineInference
                        ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-700 dark:text-emerald-300'
                        : 'bg-[var(--bg-card)] border-[var(--border-color)] text-[var(--text-muted)]'
                        }`}
                    >
                      <div className="flex items-center justify-between text-[10px] font-bold">
                        <span>Offline Video Save</span>
                        <span>{saveOfflineInference ? 'SAVE' : "DON'T SAVE"}</span>
                      </div>
                      <div className="text-[9px] opacity-80 truncate">
                        {storagePaths.offline_inference_dir || 'sequence_inference/offline'}
                      </div>
                    </button>
                  </div>
                </div>
              </div>
            </div>

            {/* ── 2. CAMERA CONNECTION SETUP (Compact Card & Small Button) ── */}
            <div className="p-3 rounded-xl bg-[var(--bg-card)] border border-[var(--border-color)] space-y-2.5">
              <div className="flex items-center justify-between pb-1.5 border-b border-[var(--border-color)]">
                <div className="flex items-center gap-1.5">
                  <div className="w-5 h-5 rounded-md bg-[var(--accent-pond-subtle)] text-[var(--accent-pond)] flex items-center justify-center border border-[var(--border-color)]">
                    <Radio className="w-3 h-3" />
                  </div>
                  <span className="text-xs font-bold text-[var(--text-primary)]">
                    Camera Connection
                  </span>
                </div>
                {/* Interface Switcher Pills */}
                <div className="inline-flex items-center gap-1 p-0.5 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
                  <button
                    type="button"
                    disabled={isRecording}
                    onClick={() => {
                  
                      setNewType('usb');
                      setErrorMessage(null);
                    }}
                    className={`px-2.5 py-0.5 rounded-md text-[11px] font-bold flex items-center gap-1 transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${newType === 'usb'
                      ? 'bg-[var(--accent-pond)] text-white shadow-xs'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                      }`}
                  >
                    <Usb className="w-3 h-3" /> USB
                  </button>
                  <button
                    type="button"
                    disabled={isRecording}
                    onClick={() => {
                  
                      setNewType('ip');
                      setErrorMessage(null);
                    }}
                    className={`px-2.5 py-0.5 rounded-md text-[11px] font-bold flex items-center gap-1 transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${newType === 'ip'
                      ? 'bg-[var(--accent-pond)] text-white shadow-xs'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                      }`}
                  >
                    <Wifi className="w-3 h-3" /> IP / PoE
                  </button>
                </div>
              </div>

              {/* Camera Name Input */}
              <div>
                <label className="block text-[10px] font-bold text-[var(--text-secondary)] mb-0.5">
                  Camera Label
                </label>
                <input
                  type="text"
                  disabled={isRecording}
                  placeholder={newType === 'usb' ? (detectedUsb?.name || 'e.g., Dock Inspection OAK-D') : 'e.g., Cam 01'}
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  className="w-full px-2.5 py-1 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)] text-xs font-medium text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-hidden focus:border-[var(--accent-pond)] focus:bg-[var(--bg-card)] transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                />
              </div>

              {/* Interface Details: Compact */}
              {(() => {
                const isCurrentAdded = newType === 'usb'
                  ? isDeviceAlreadyConfigured(detectedUsb)
                  : isDeviceAlreadyConfigured(null, newIp);

                return (
                  <>
                    {newType === 'usb' ? (
                      <div className="p-2 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)] flex items-center justify-between gap-2.5">
                        <div className="flex items-center gap-2 min-w-0">
                          <div className="w-6 h-6 rounded-md bg-[var(--bg-card)] border border-[var(--border-color)] flex items-center justify-center text-[var(--accent-pond)] shrink-0">
                            <Usb className="w-3.5 h-3.5" />
                          </div>
                          <div className="min-w-0">
                            {detectedUsb ? (
                              <>
                                <div className="flex items-center gap-1.5">
                                  <span className="text-xs font-bold text-[var(--text-primary)] truncate">
                                    {detectedUsb.name}
                                  </span>
                                  <span className={`px-1.5 py-0.2 rounded text-[8px] font-mono font-bold border ${isCurrentAdded
                                    ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30'
                                    : 'bg-[var(--accent-main)]/15 text-[var(--accent-main)] border-[var(--accent-main)]/30'}`}>
                                    {isCurrentAdded ? 'CONFIGURED' : 'READY'}
                                  </span>
                                </div>
                                <span className="text-[9px] text-[var(--text-muted)] font-mono block truncate">
                                  {detectedUsb.mxid ? `ID: ${detectedUsb.mxid}` : `Address: ${detectedUsb.ip_or_id}`}
                                </span>
                              </>
                            ) : (
                              <div>
                                <span className="text-xs font-bold text-[var(--text-primary)] block">
                                  No USB Device Detected
                                </span>
                                <span className="text-[9px] text-[var(--text-muted)]">
                                  Plug in camera and scan
                                </span>
                              </div>
                            )}
                          </div>
                        </div>

                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={isRecording || isScanning}
                          onClick={handleDetectUsb}
                          className="h-6 px-2 text-[11px] font-bold shrink-0 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {isScanning ? (
                            <Loader2 className="w-3 h-3 animate-spin text-[var(--accent-pond)]" />
                          ) : (
                            'Scan'
                          )}
                        </Button>
                      </div>
                    ) : (
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between">
                          <label className="block text-[10px] font-bold text-[var(--text-secondary)]">
                            IP Address / Hostname
                          </label>
                          <button
                            type="button"
                            disabled={isRecording || isScanning}
                            onClick={scanUsbDevices}
                            className="text-[10px] font-medium text-[var(--accent-pond)] hover:underline flex items-center gap-1 cursor-pointer disabled:opacity-50"
                          >
                            {isScanning ? <Loader2 className="w-2.5 h-2.5 animate-spin" /> : <RefreshCw className="w-2.5 h-2.5" />}
                            Scan Network
                          </button>
                        </div>
                        <input
                          type="text"
                          disabled={isRecording}
                          placeholder="e.g., 192.168.1.100"
                          value={newIp}
                          onChange={(e) => setNewIp(e.target.value)}
                          className="w-full px-2.5 py-1 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)] text-xs font-mono font-medium text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-hidden focus:border-[var(--accent-pond)] focus:bg-[var(--bg-card)] transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                        />
                        {isCurrentAdded && (
                          <span className="text-[10px] font-semibold text-emerald-600 dark:text-emerald-400 block">
                            ● This IP camera is already registered in Configured Cameras below.
                          </span>
                        )}
                      </div>
                    )}

                    {/* Form Error Banner */}
                    {errorMessage && !errorCameraId && (
                      <div className="p-2 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-600 dark:text-rose-400 text-[11px] flex items-start gap-1.5">
                        <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-rose-500" />
                        <div className="min-w-0">
                          <span className="font-bold">Error: </span>
                          <span className="leading-relaxed break-words">{errorMessage}</span>
                        </div>
                      </div>
                    )}

                    {/* Compact Small Action Button (Right-aligned / Compact) */}
                    <div className="flex justify-end pt-0.5">
                      <Button
                        variant={isCurrentAdded ? "secondary" : "primary"}
                        size="sm"
                        disabled={
                          isRecording ||
                          connectingId === 'new' ||
                          isCurrentAdded ||
                          (newType === 'usb' && !detectedUsb) ||
                          (newType === 'ip' && !newIp.trim())
                        }
                        onClick={handleAddAndConnect}
                        className="h-7 px-3.5 text-xs font-bold flex items-center gap-1.5 cursor-pointer shadow-xs disabled:opacity-60 disabled:cursor-not-allowed"
                      >
                        {connectingId === 'new' ? (
                          <>
                            <Loader2 className="w-3 h-3 animate-spin" />
                            Connecting...
                          </>
                        ) : isCurrentAdded ? (
                          'Already Added'
                        ) : (
                          'Add & Connect'
                        )}
                      </Button>
                    </div>
                  </>
                );
              })()}
            </div>

            {/* ── 3. SAVED / REGISTERED CAMERAS (Compact Cards with Left Active Dot) ── */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between px-0.5">
                <span className="text-[10px] font-black uppercase tracking-wider text-[var(--text-muted)]">
                  Configured Cameras {savedCameras.length > 0 && `(${savedCameras.length})`}
                </span>
                <button
                  type="button"
                  onClick={() => refreshAll()}
                  disabled={isRecording || isLoadingList}
                  title="Refresh device list"
                  className="p-1 rounded border border-[var(--border-color)] bg-[var(--bg-card)] text-[var(--text-secondary)] hover:text-[var(--accent-pond)] hover:border-[var(--accent-pond)] transition-all cursor-pointer flex items-center gap-1 text-[10px] px-1.5 font-medium disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <RefreshCw className={`w-2.5 h-2.5 ${isLoadingList ? 'animate-spin text-[var(--accent-pond)]' : ''}`} />
                  Refresh
                </button>
              </div>

              {savedCameras.length === 0 && !isLoadingList && (
                <div className="p-2.5 rounded-xl border border-dashed border-[var(--border-color)] text-center text-[11px] text-[var(--text-muted)] bg-[var(--bg-card-subtle)]">
                  No cameras registered yet. Use Add &amp; Connect above to save cameras.
                </div>
              )}

              <div className="space-y-1.5">
                {savedCameras.map((row) => {
                  const usb = isUsbAddress(row.ip_address);
                  const isActive = activeCameraId === row.id && Boolean(config.connected);
                  const isConnecting = connectingId === row.id;
                  const isRowFailed = errorCameraId === row.id;

                  return (
                    <div
                      key={row.id}
                      className={`p-2 rounded-xl border flex flex-col gap-1 transition-all ${isRowFailed
                        ? 'border-rose-500/50 bg-rose-500/5'
                        : isActive
                          ? 'border-emerald-500/40 bg-emerald-500/5'
                          : 'border-[var(--border-color)] bg-[var(--bg-card)]'
                        }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          {/* Icon with subtle Active indicator dot on the left */}
                          <div
                            className={`relative w-7 h-7 rounded-lg border flex items-center justify-center shrink-0 ${isRowFailed
                              ? 'bg-rose-500/15 border-rose-500/30 text-rose-500'
                              : isActive
                                ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-600 dark:text-emerald-400'
                                : 'bg-[var(--accent-pond-subtle)] border-[var(--border-color)] text-[var(--accent-pond)]'
                              }`}
                          >
                            {usb ? <Usb className="w-3.5 h-3.5" /> : <Wifi className="w-3.5 h-3.5" />}
                            {/* Subtle active pulse dot at left on the camera badge */}
                            {isActive && (
                              <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-emerald-500 ring-1 ring-[var(--bg-card)] animate-pulse" />
                            )}
                          </div>

                          {/* Name and specs without bulky middle badge */}
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="text-xs font-bold text-[var(--text-primary)] truncate max-w-[170px] sm:max-w-[260px]">
                                {row.name}
                              </span>
                              {isActive ? (
                                <span className="text-[9px] font-mono font-bold text-emerald-600 dark:text-emerald-400">
                                  ● LIVE
                                </span>
                              ) : isRowFailed ? (
                                <span className="text-[9px] font-mono font-bold text-rose-500">
                                  ● OFFLINE
                                </span>
                              ) : null}
                            </div>
                            <span className="text-[10px] text-[var(--text-muted)] font-mono block truncate">
                              {usb ? 'USB' : row.ip_address} • {row.resolution || '1920x1080'} • {row.fps || 30}fps
                            </span>
                          </div>
                        </div>

                        {/* Actions */}
                        <div className="flex items-center gap-1 shrink-0">
                          <Button
                            variant={isActive ? 'secondary' : 'primary'}
                            size="sm"
                            disabled={isRecording || isConnecting}
                            onClick={() => handleConnectSaved(row)}
                            className="h-6 text-[11px] px-2.5 font-bold disabled:opacity-50 disabled:cursor-not-allowed"
                          >
                            {isConnecting ? (
                              <Loader2 className="w-2.5 h-2.5 animate-spin" />
                            ) : isActive ? (
                              'Reconnect'
                            ) : (
                              'Connect'
                            )}
                          </Button>
                          <button
                            type="button"
                            onClick={() => handleDelete(row)}
                            disabled={isRecording || deletingId === row.id}
                            title="Remove camera"
                            className="p-1 rounded-md border border-[var(--border-color)] bg-[var(--bg-card)] text-[var(--text-muted)] hover:text-red-500 hover:border-red-400 transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                          >
                            {deletingId === row.id ? (
                              <Loader2 className="w-3 h-3 animate-spin" />
                            ) : (
                              <Trash2 className="w-3 h-3" />
                            )}
                          </button>
                        </div>
                      </div>

                      {/* Error Banner if connection failed */}
                      {isRowFailed && errorMessage && (
                        <div className="p-1.5 rounded-md bg-rose-500/10 border border-rose-500/30 text-rose-600 dark:text-rose-400 text-[10px] flex items-start gap-1">
                          <AlertCircle className="w-3 h-3 shrink-0 mt-0.5 text-rose-500" />
                          <span className="leading-tight break-words">{errorMessage}</span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}

        {activeTab === 'image' && (
          <div className="space-y-3.5 p-0.5">
            {/* 1. SENSOR GAIN (ISO) */}
            <div className="p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] space-y-1.5">
              <div className="flex items-center justify-between text-xs font-bold text-[var(--text-primary)]">
                <div className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-amber-500" />
                  <span>Sensor Gain (ISO)</span>
                </div>
                <span className="font-mono text-xs font-bold text-amber-500 bg-amber-500/10 px-2 py-0.5 rounded">
                  ISO {localConfig.gain ?? localConfig.iso ?? 100}
                </span>
              </div>
              <input
                type="range"
                min={100}
                max={1600}
                step={10}
                disabled={isRecording}
                value={localConfig.gain ?? localConfig.iso ?? 100}
                onChange={(e) => {
                  const val = parseInt(e.target.value, 10);
                  setLocalConfig({ ...localConfig, gain: val, iso: val, autoExposure: false });
                }}
                style={getSliderStyle(localConfig.gain ?? localConfig.iso ?? 100, 100, 1600)}
                className="w-full h-1.5 rounded cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed"
              />
              <div className="flex justify-between text-[9px] text-[var(--text-muted)] font-mono">
                <span>100 (Clean)</span>
                <span>400 (Standard)</span>
                <span>800 (Boost)</span>
                <span>1600 (Max)</span>
              </div>
            </div>

            {/* 2. FOCUS (LENS POSITION) */}
            <div className="p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] space-y-1.5">
              <div className="flex items-center justify-between text-xs font-bold text-[var(--text-primary)]">
                <div className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-[var(--accent-main)]" />
                  <span>Focus Lens Position</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isRecording}
                    onClick={() => {
                  
                      setLocalConfig({ ...localConfig, autoFocus: !localConfig.autoFocus });
                    }}
                    className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                      localConfig.autoFocus
                        ? 'bg-[var(--accent-main)] text-white shadow-xs'
                        : 'bg-[var(--btn-secondary-bg)] text-[var(--text-secondary)] border border-[var(--border-color)]'
                    }`}
                  >
                    {localConfig.autoFocus ? 'AUTO (AF)' : 'MANUAL'}
                  </button>
                  <span className="font-mono text-xs font-bold text-[var(--accent-main)] bg-[var(--accent-main)]/10 px-2 py-0.5 rounded">
                    {localConfig.focus ?? 120} / 255
                  </span>
                </div>
              </div>
              <input
                type="range"
                min={0}
                max={255}
                step={1}
                disabled={isRecording}
                value={localConfig.focus ?? 120}
                onChange={(e) => {
                  setLocalConfig({ ...localConfig, focus: parseInt(e.target.value, 10), autoFocus: false });
                }}
                style={getSliderStyle(localConfig.focus ?? 120, 0, 255)}
                className="w-full h-1.5 rounded cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed"
              />
              <div className="flex justify-between text-[9px] text-[var(--text-muted)] font-mono">
                <span>0 (Far / Infinity)</span>
                <span>120 (Standard)</span>
                <span>255 (Macro / Close)</span>
              </div>
            </div>

            {/* 3. EXPOSURE (SHUTTER TIME) */}
            <div className="p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] space-y-1.5">
              <div className="flex items-center justify-between text-xs font-bold text-[var(--text-primary)]">
                <div className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-amber-400" />
                  <span>Exposure Shutter Time</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isRecording}
                    onClick={() => {
                  
                      setLocalConfig({ ...localConfig, autoExposure: !localConfig.autoExposure });
                    }}
                    className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                      localConfig.autoExposure
                        ? 'bg-[var(--accent-pond)] text-white shadow-xs'
                        : 'bg-[var(--btn-secondary-bg)] text-[var(--text-secondary)] border border-[var(--border-color)]'
                    }`}
                  >
                    {localConfig.autoExposure ? 'AUTO (AE)' : 'MANUAL'}
                  </button>
                  <span className="font-mono text-xs font-bold text-[var(--accent-pond)] bg-[var(--accent-pond-subtle)] px-2 py-0.5 rounded">
                    {localConfig.exposure ?? 10} ms
                  </span>
                </div>
              </div>
              <input
                type="range"
                min={1}
                max={33}
                step={1}
                disabled={isRecording}
                value={localConfig.exposure ?? 10}
                onChange={(e) => {
                  setLocalConfig({ ...localConfig, exposure: parseInt(e.target.value, 10), autoExposure: false });
                }}
                style={getSliderStyle(localConfig.exposure ?? 10, 1, 33)}
                className="w-full h-1.5 rounded cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed"
              />
              <div className="flex justify-between text-[9px] text-[var(--text-muted)] font-mono">
                <span>1 ms (Fast)</span>
                <span>16 ms (Mid)</span>
                <span>33 ms (Max Light)</span>
              </div>
            </div>

            {/* 4. TONE CONTROLS (Brightness & Contrast) */}
            <div className="pt-2 border-t border-[var(--border-color)] space-y-3">
              <div>
                <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-secondary)] mb-1">
                  <span>Brightness</span>
                  <span className="font-mono text-xs font-bold text-[var(--text-primary)]">
                    {(localConfig.brightness ?? 0) > 0 ? `+${localConfig.brightness}` : (localConfig.brightness ?? 0)}
                  </span>
                </div>
                <input
                  type="range"
                  min={-50}
                  max={50}
                  disabled={isRecording}
                  value={localConfig.brightness ?? 0}
                  onChange={(e) => setLocalConfig({ ...localConfig, brightness: parseInt(e.target.value, 10) })}
                  style={getSliderStyle(localConfig.brightness ?? 0, -50, 50)}
                  className="w-full h-1.5 rounded cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-secondary)] mb-1">
                  <span>Contrast</span>
                  <span className="font-mono text-xs font-bold text-[var(--text-primary)]">
                    {localConfig.contrast ?? 50}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  disabled={isRecording}
                  value={localConfig.contrast ?? 50}
                  onChange={(e) => setLocalConfig({ ...localConfig, contrast: parseInt(e.target.value, 10) })}
                  style={getSliderStyle(localConfig.contrast ?? 50, 0, 100)}
                  className="w-full h-1.5 rounded cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                />
              </div>
            </div>
          </div>
        )}

        {activeTab === 'oak' && (
          <div className="space-y-2.5 p-0.5">
            <div className="p-2.5 rounded-xl bg-[var(--accent-pond-subtle)] border border-[var(--border-color)] text-xs leading-relaxed text-[var(--text-primary)]">
              <div className="font-bold flex items-center gap-1.5 text-[var(--accent-pond)] mb-0.5">
                <Cpu className="w-3.5 h-3.5" />
                On-Device VPU Neural Engine
              </div>
              The neural inference pipeline runs on the OAK camera, outputting bounding box coordinates directly at zero CPU overhead.
            </div>

            <div className="space-y-1.5 text-xs">
              <div className="flex justify-between py-1 border-b border-[var(--border-color)]">
                <span className="text-[var(--text-secondary)]">Pipeline Mode</span>
                <span className="font-mono font-bold text-[var(--accent-pond)]">DepthAI Spatial Detection (YOLOv8)</span>
              </div>
              <div className="flex justify-between py-1 border-b border-[var(--border-color)]">
                <span className="text-[var(--text-secondary)]">Hardware Status</span>
                <span className={`font-mono font-bold ${config.connected ? 'text-emerald-500' : 'text-slate-400'}`}>
                  {config.connected ? 'Online • DepthAI Device Connected' : 'Standby • No Device Connected'}
                </span>
              </div>
              <div className="flex justify-between py-1 border-b border-[var(--border-color)]">
                <span className="text-[var(--text-secondary)]">Target VPU Latency</span>
                <span className="font-mono font-bold text-[var(--text-primary)]">~6.4 ms / frame</span>
              </div>
              <div className="flex justify-between py-1">
                <span className="text-[var(--text-secondary)]">Active Profile</span>
                <span className="font-mono font-bold text-[var(--text-primary)]">
                  {localConfig.resolution} @ {localConfig.targetFps} FPS
                </span>
              </div>
            </div>
          </div>
        )}
      </div>

      <FolderBrowserModal
        isOpen={isFolderBrowserOpen}
        onClose={() => setIsFolderBrowserOpen(false)}
        initialPath={savedOutputDir || defaultOutputDir || ''}
        defaultPath={defaultOutputDir || ''}
        onSelect={async (path) => {
          const res = await saveOutputFolder(path);
          if (!res.ok) {
            setErrorMessage(res.error || 'Failed to update output folder');
          }
          setIsFolderBrowserOpen(false);
        }}
      />
    </Modal>
  );
};
