import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  FileVideo,
  Maximize2,
  Minimize2,
  MoreVertical,
  Power,
  Settings,
  Trash2,
} from 'lucide-react';

interface CanvasSourceMenuProps {
  isCameraSource: boolean;
  isCameraConnected: boolean;
  isStreaming: boolean;
  resolution?: string;
  isFullscreen?: boolean;
  hasActiveVideo?: boolean;
  isRunning?: boolean;
  onToggleFullscreen?: () => void;
  onSwitchToOfflineVideo?: () => void;
  onSwitchToLiveCamera?: () => void;
  onConnectCamera?: () => void;
  onDisconnectCamera?: () => void;
  onOpenCameraSettings?: () => void;
  onClearVideo?: () => void;
}

export const CanvasSourceMenu: React.FC<CanvasSourceMenuProps> = ({
  isCameraSource,
  isCameraConnected,
  isStreaming,
  resolution = '1920x1080',
  isFullscreen = false,
  hasActiveVideo = false,
  isRunning = false,
  onToggleFullscreen,
  onSwitchToOfflineVideo,
  onSwitchToLiveCamera,
  onConnectCamera,
  onDisconnectCamera,
  onOpenCameraSettings,
  onClearVideo,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [menuOpen]);

  const isLiveCamView = isCameraSource && isCameraConnected;
  const badgeTitle = isLiveCamView
    ? isStreaming
      ? 'OAK-D LIVE'
      : 'OAK-D STANDBY'
    : isCameraConnected
      ? 'OFFLINE VIDEO'
      : 'NO CAMERA';
  const badgeSub = isLiveCamView
    ? isStreaming
      ? resolution.replace('x', '×')
      : 'STREAM OFF'
    : 'OFFLINE MODE';
  const isGreenDot = isLiveCamView && isStreaming;

  return (
    <div
      ref={rootRef}
      onClick={(e) => e.stopPropagation()}
      className="absolute top-5 right-5 sm:top-6 sm:right-6 z-40 flex items-center gap-1.5 sm:gap-2 select-none"
    >
      {/* Clear video action when an offline video is loaded and idle */}
      {!isLiveCamView && hasActiveVideo && !isRunning && onClearVideo && (
        <button
          type="button"
          onClick={onClearVideo}
          title="Clear video and results"
          aria-label="Clear video"
          className="h-9 px-2.5 sm:px-3 rounded-xl border border-[var(--status-bad-border)] bg-[var(--status-bad-bg)] text-[var(--status-bad-text)] hover:bg-[var(--status-bad)] hover:text-white text-xs font-bold flex items-center gap-1.5 shadow-sm backdrop-blur-md transition-all cursor-pointer active:scale-95"
        >
          <Trash2 className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">Clear</span>
        </button>
      )}

      {/* Status Pill */}
      <div className="flex items-center gap-2 h-9 px-3 rounded-xl border border-[var(--border-color)] bg-[var(--bg-card)]/95 backdrop-blur-md shadow-sm">
        <span
          className={`w-2 h-2 rounded-full shrink-0 ${
            isGreenDot ? 'bg-[var(--status-ok)] animate-pulse' : 'bg-[var(--idle)]'
          }`}
        />
        <div className="leading-tight">
          <div className="text-[10px] sm:text-[11px] font-extrabold tracking-wide text-[var(--text-primary)] whitespace-nowrap">
            {badgeTitle}
          </div>
          <div className="text-[9px] sm:text-[10px] font-mono text-[var(--text-muted)] whitespace-nowrap">
            {badgeSub}
          </div>
        </div>
      </div>

      {/* 3-Dot Action Menu */}
      <div className="relative">
        <button
          type="button"
          onClick={() => setMenuOpen((prev) => !prev)}
          title="Source & camera options"
          aria-label="Source & camera options"
          aria-expanded={menuOpen}
          className={`w-9 h-9 rounded-xl border bg-[var(--bg-card)]/95 backdrop-blur-md shadow-sm flex items-center justify-center transition-colors cursor-pointer ${
            menuOpen
              ? 'border-[var(--accent-main)] text-[var(--accent-main)]'
              : 'border-[var(--border-color)] text-[var(--text-primary)] hover:border-[var(--accent-main)]/60'
          }`}
        >
          <MoreVertical className="w-4 h-4" />
        </button>

        {menuOpen && (
          <div className="absolute right-0 mt-2 w-48 rounded-xl border border-[var(--border-color)] bg-[var(--bg-card)] shadow-xl p-1.5 space-y-0.5 text-xs font-semibold z-50">
            {isLiveCamView ? (
              <>
                {onSwitchToOfflineVideo && (
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => {
                      setMenuOpen(false);
                      onSwitchToOfflineVideo();
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left transition-colors ${
                      isRunning
                        ? 'text-[var(--text-muted)] opacity-50 cursor-not-allowed'
                        : 'text-[var(--text-primary)] hover:bg-[var(--bg-card-subtle)] cursor-pointer'
                    }`}
                  >
                    <FileVideo className="w-3.5 h-3.5 shrink-0" />
                    <span>Offline Video</span>
                  </button>
                )}

                {onOpenCameraSettings && (
                  <button
                    type="button"
                    onClick={() => {
                      setMenuOpen(false);
                      onOpenCameraSettings();
                    }}
                    className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-card-subtle)] transition-colors cursor-pointer"
                  >
                    <Settings className="w-3.5 h-3.5 shrink-0" />
                    <span>Camera Settings</span>
                  </button>
                )}

                {onToggleFullscreen && (
                  <button
                    type="button"
                    onClick={() => {
                      setMenuOpen(false);
                      onToggleFullscreen();
                    }}
                    className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-card-subtle)] transition-colors cursor-pointer"
                  >
                    {isFullscreen ? (
                      <Minimize2 className="w-3.5 h-3.5 shrink-0" />
                    ) : (
                      <Maximize2 className="w-3.5 h-3.5 shrink-0" />
                    )}
                    <span>{isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}</span>
                  </button>
                )}

                {onDisconnectCamera && (
                  <>
                    <div className="h-px bg-[var(--border-color)] my-1" />
                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() => {
                        setMenuOpen(false);
                        onDisconnectCamera();
                      }}
                      className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left transition-colors ${
                        isRunning
                          ? 'text-[var(--text-muted)] opacity-50 cursor-not-allowed'
                          : 'text-[var(--status-bad-text)] hover:bg-[var(--status-bad-bg)] cursor-pointer'
                      }`}
                    >
                      <Power className="w-3.5 h-3.5 shrink-0" />
                      <span>Disconnect Camera</span>
                    </button>
                  </>
                )}
              </>
            ) : isCameraConnected ? (
              onSwitchToLiveCamera && (
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() => {
                    setMenuOpen(false);
                    onSwitchToLiveCamera();
                  }}
                  className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left transition-colors ${
                    isRunning
                      ? 'text-[var(--text-muted)] opacity-50 cursor-not-allowed'
                      : 'text-[var(--status-normal-text)] hover:bg-[var(--status-normal-bg)] cursor-pointer'
                  }`}
                >
                  <Camera className="w-3.5 h-3.5 shrink-0" />
                  <span>Live Camera</span>
                </button>
              )
            ) : (
              onConnectCamera && (
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onConnectCamera();
                  }}
                  className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left text-[var(--status-normal-text)] hover:bg-[var(--status-normal-bg)] transition-colors cursor-pointer"
                >
                  <Power className="w-3.5 h-3.5 shrink-0" />
                  <span>Connect Camera</span>
                </button>
              )
            )}
          </div>
        )}
      </div>
    </div>
  );
};
