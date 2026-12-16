import React, { useState } from 'react';
import {
  AlertTriangle,
  Crop,
  FolderOpen,
  Lightbulb,
  Loader2,
  Play,
  Settings,
  Trash2,
  X,
} from 'lucide-react';
import type { DetectionSetupStatus, TrainingRoi } from '../../types/trainingTypes';
import { FolderBrowserModal } from './FolderBrowserModal';

interface TrainingDetailsCardProps {
  modelName: string;
  prompt: string;
  outputDir: string;
  savedOutputDir: string;
  defaultOutputDir: string;
  roi: TrainingRoi | null;
  detectionSetup: DetectionSetupStatus | null;
  isStarting: boolean;
  onChangeModelName: (value: string) => void;
  onChangePrompt: (value: string) => void;
  onChangeOutputDir: (value: string) => void;
  onSaveOutputDir: (value: string) => void;
  onClearRoi: () => void;
  onStartTraining: () => void;
  onClearVideo: () => void;
}

export const TrainingDetailsCard: React.FC<TrainingDetailsCardProps> = ({
  modelName,
  prompt,
  outputDir,
  savedOutputDir,
  defaultOutputDir,
  roi,
  detectionSetup,
  isStarting,
  onChangeModelName,
  onChangePrompt,
  onChangeOutputDir,
  onSaveOutputDir,
  onClearRoi,
  onStartTraining,
  onClearVideo,
}) => {
  const [folderModalOpen, setFolderModalOpen] = useState(false);
  const isDirtyOutput = outputDir.trim() !== savedOutputDir;

  const handleBrowseFolder = async () => {
    const electronApi = (window as any).electronAPI;
    if (electronApi && typeof electronApi.selectFolder === 'function') {
      try {
        const picked = await electronApi.selectFolder();
        if (picked) {
          onChangeOutputDir(picked);
          onSaveOutputDir(picked);
        }
        return;
      } catch {
        // Fall back to cross-platform backend folder browser modal
      }
    }
    setFolderModalOpen(true);
  };

  return (
    <div className="w-full lg:w-[340px] xl:w-[370px] lg:h-full lg:min-h-0 shrink-0 rounded-2xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)] flex flex-col overflow-hidden">
      <div className="flex-1 min-h-0 overflow-y-auto p-4 flex flex-col gap-3 custom-scrollbar">
        <div className="flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2">
            <Settings className="w-4 h-4 text-[var(--accent-main)]" />
            <h4 className="text-sm font-extrabold text-[var(--text-primary)]">
              Training Details
            </h4>
          </div>
          <span className="px-2 py-0.5 rounded-md bg-[var(--accent-pond-subtle)] text-[var(--accent-main)] text-[10px] font-bold">
            Detect → Train
          </span>
        </div>

        {detectionSetup && !detectionSetup.ok && (
          <div className="p-2.5 rounded-lg bg-[var(--status-bad-bg)] border border-[var(--status-bad-border)] flex items-start gap-2 text-[11px] text-[var(--status-bad-text)] leading-snug shrink-0">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            <span className="break-words">{detectionSetup.message}</span>
          </div>
        )}

        {/* Training Name */}
        <div className="flex flex-col gap-1 shrink-0">
          <label className="text-xs font-bold text-[var(--text-primary)]">
            Training Name <span className="text-rose-500">*</span>
          </label>
          <input
            type="text"
            value={modelName}
            onChange={(e) => onChangeModelName(e.target.value)}
            placeholder="e.g. Assembling Box Model"
            className="w-full px-3 py-2 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-xs text-[var(--text-primary)] font-medium placeholder:text-[var(--text-muted)] select-text focus:outline-none focus:border-[var(--accent-main)] transition-colors"
          />
        </div>

        {/* Output Folder */}
        <div className="flex flex-col gap-1 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <label className="text-xs font-bold text-[var(--text-primary)] flex items-center gap-1.5">
              <FolderOpen className="w-3.5 h-3.5 text-[var(--accent-main)]" />
              <span>Output Folder</span>
            </label>
            {savedOutputDir && !isDirtyOutput && (
              <span className="text-[10px] font-bold text-[var(--status-normal-text,#059669)]">
                Saved in DB
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 select-text">
            <input
              type="text"
              value={outputDir}
              onChange={(e) => onChangeOutputDir(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && outputDir.trim()) {
                  onSaveOutputDir(outputDir.trim());
                }
              }}
              placeholder={savedOutputDir || defaultOutputDir || 'Select folder (saved in DB)'}
              title={outputDir || savedOutputDir || defaultOutputDir}
              className="flex-1 min-w-0 px-3 py-2 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-xs text-[var(--text-primary)] font-mono placeholder:text-[var(--text-muted)] select-text focus:outline-none focus:border-[var(--accent-main)] transition-colors"
            />
            {isDirtyOutput && (
              <button
                type="button"
                onClick={() => onSaveOutputDir(outputDir.trim())}
                className="h-[34px] px-2.5 rounded-lg bg-[var(--btn-primary-bg)] hover:bg-[var(--btn-primary-hover)] text-[var(--btn-primary-text)] text-xs font-bold shrink-0 cursor-pointer transition-colors"
                title="Save output folder in DB for training & inference"
              >
                Save
              </button>
            )}
            <button
              type="button"
              onClick={handleBrowseFolder}
              className="h-[34px] px-3 rounded-lg bg-[var(--bg-card)] hover:bg-[var(--btn-secondary-hover)] border border-[var(--border-color)] text-xs font-bold text-[var(--text-primary)] flex items-center gap-1.5 shrink-0 cursor-pointer transition-colors"
              title="Browse folders (Windows & Linux)"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[var(--accent-main)]" />
              <span>Browse</span>
            </button>
          </div>
        </div>

        {/* Detection Search Area (ROI) Summary */}
        <div className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Crop className="w-3.5 h-3.5 text-[var(--accent-main)] shrink-0" />
            <div className="min-w-0">
              <p className="text-[11px] font-bold text-[var(--text-primary)] leading-tight">
                Detection ROI
              </p>
              <p className="text-[10.5px] text-[var(--text-muted)] font-mono truncate">
                {roi
                  ? `[${roi[0]}, ${roi[1]}, ${roi[2]}, ${roi[3]}] (${roi[2] - roi[0]}×${roi[3] - roi[1]} px)`
                  : 'Full Frame (optional: Draw ROI on video)'}
              </p>
            </div>
          </div>
          {roi && (
            <button
              type="button"
              onClick={onClearRoi}
              className="p-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-card-subtle)] transition-colors cursor-pointer shrink-0"
              title="Reset ROI to full frame"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {/* Training Prompt */}
        <div className="flex flex-col gap-1 shrink-0">
          <label className="text-xs font-bold text-[var(--text-primary)] shrink-0">
            Training Prompt <span className="text-rose-500">*</span>
          </label>
          <div className="relative">
            <textarea
              maxLength={500}
              value={prompt}
              onChange={(e) => onChangePrompt(e.target.value)}
              placeholder={"1. open box\n2. put mouse in box\n3. put instruction card..."}
              className="w-full h-24 px-3 py-2 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-xs text-[var(--text-primary)] font-medium placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--accent-main)] transition-colors resize-none pb-6"
            />
            <span className="absolute bottom-2 right-3 text-[10px] font-medium text-[var(--text-muted)]">
              {prompt.length} / 500
            </span>
          </div>
        </div>

        {/* Tip Banner */}
        <div className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] flex items-start gap-2 text-[11px] text-[var(--accent-main)] leading-relaxed shrink-0">
          <Lightbulb className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span>
            Automatically detects SOP objects inside your video (or selected ROI), trains the detector, and builds the sequence model in one run.
          </span>
        </div>
      </div>

      {/* Fixed Action Row */}
      <div className="shrink-0 px-4 py-3 border-t border-[var(--border-color)] bg-[var(--bg-card-subtle)]">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={isStarting}
            onClick={onStartTraining}
            className="flex-1 h-9 rounded-lg bg-[var(--btn-primary-bg)] hover:bg-[var(--btn-primary-hover)] text-[var(--btn-primary-text)] font-bold text-xs flex items-center justify-center gap-1.5 shadow-sm cursor-pointer active:scale-98 transition-all disabled:opacity-60"
          >
            {isStarting ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5 fill-current" />
            )}
            <span>Start Training</span>
          </button>

          <button
            type="button"
            disabled={isStarting}
            onClick={onClearVideo}
            title="Clear selected video"
            className="h-9 px-3.5 rounded-lg bg-rose-600 hover:bg-rose-700 active:bg-rose-800 text-white font-bold text-xs flex items-center justify-center gap-1.5 shadow-sm shadow-rose-600/20 cursor-pointer active:scale-95 transition-all border border-rose-500 shrink-0 disabled:opacity-60"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Clear</span>
          </button>
        </div>
      </div>

      {/* Cross-platform folder picker modal */}
      <FolderBrowserModal
        isOpen={folderModalOpen}
        initialPath={outputDir || savedOutputDir}
        defaultPath={defaultOutputDir}
        onSelect={(picked) => {
          onChangeOutputDir(picked);
          onSaveOutputDir(picked);
        }}
        onClose={() => setFolderModalOpen(false)}
      />
    </div>
  );
};
