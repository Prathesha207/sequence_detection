import { DetectionBox, SOPStep } from '../types';

export const resetBBoxCache = () => {};

/**
 * Normalizes sop_sequence 1.0.14 detections (box_original in source pixels) into 0-100% canvas coordinates.
 */
export const mapDetections = (data: any, vw: number, vh: number): DetectionBox[] => {
  if (!data || !Array.isArray(data.detections)) {
    return [];
  }

  const srcW = Array.isArray(data.source_size) ? Number(data.source_size[0]) : 0;
  const srcH = Array.isArray(data.source_size) ? Number(data.source_size[1]) : 0;
  const width = srcW > 0 ? srcW : vw > 0 ? vw : 1280;
  const height = srcH > 0 ? srcH : vh > 0 ? vh : 720;
  const boxes: DetectionBox[] = [];

  data.detections.forEach((d: any, idx: number) => {
    const rawBox =
      Array.isArray(d.box_original) && d.box_original.length === 4
        ? d.box_original
        : d.box || d.bbox;
    if (!Array.isArray(rawBox) || rawBox.length !== 4) return;

    const [x1, y1, x2, y2] = rawBox;
    const px = (x1 / width) * 100;
    const py = (y1 / height) * 100;
    const pw = ((x2 - x1) / width) * 100;
    const ph = ((y2 - y1) / height) * 100;

    const rawLabel = d.name ?? d.label ?? '';
    const label = rawLabel ? String(rawLabel).replace(/_/g, ' ') : '';
    const conf = typeof d.conf === 'number' ? d.conf : typeof d.confidence === 'number' ? d.confidence : 0;

    boxes.push({
      id: d.id !== undefined && d.id !== null ? String(d.id) : `det-${idx}`,
      species: label,
      confidence: conf,
      isAnomaly: d.isAnomaly === true,
      x: Math.max(0, Math.min(100, px)),
      y: Math.max(0, Math.min(100, py)),
      width: Math.max(0, Math.min(100, pw)),
      height: Math.max(0, Math.min(100, ph)),
      bbox: [x1, y1, x2, y2],
    });
  });

  return boxes;
};

/**
 * Maps sop_sequence 1.0.14 step status/kind verbatim.
 */
export const mapBackendResultToSOPSteps = (data: any): {
  steps: SOPStep[];
  sequence: number[];
  doing: number | null;
  totalSteps: number;
  stepsDoneCount: number;
  stepsProgress: number;
  isAnomaly: boolean;
  verdict: 'NORMAL' | 'ANOMALY' | 'UNCERTAIN' | null;
} => {
  if (!data) {
    return {
      steps: [],
      sequence: [],
      doing: null,
      totalSteps: 0,
      stepsDoneCount: 0,
      stepsProgress: 0,
      isAnomaly: false,
      verdict: null,
    };
  }

  const rawSteps = Array.isArray(data.steps) ? data.steps : [];
  const mlSeq = Array.isArray(data.sequence) ? data.sequence : [];
  const orderDone: number[] = Array.isArray(data.order_done)
    ? data.order_done.map(Number)
    : mlSeq.every((x: any) => typeof x === 'number')
      ? mlSeq.map(Number)
      : [];

  const activeItem = mlSeq.find(
    (s: any) => typeof s === 'object' && (s.kind === 'doing' || s.kind === 'taken' || s.kind === 'confirming' || s.kind === 'warning')
  );
  const inProg = Array.isArray(data.in_progress) && data.in_progress.length > 0 ? Number(data.in_progress[0]) : null;
  const doing: number | null = activeItem ? Number(activeItem.step) : inProg;
  const mlStatus = String(data.ml_status || data.status || '');
  const isAnomaly = mlStatus === 'OUT OF ORDER' || data.verdict === 'ANOMALY';
  const verdict =
    data.verdict === 'NORMAL' || data.verdict === 'ANOMALY' || data.verdict === 'UNCERTAIN'
      ? data.verdict
      : null;

  const normalizeStatus = (raw: string): SOPStep['st'] => {
    const low = raw.trim().toLowerCase();
    if (low === 'ok' || low === 'done') return 'done';
    if (low === 'out of order' || low === 'out_of_order') return 'out_of_order';
    if (low === 'removed' || low === 'undone') return 'undone';
    if (low === 'missing') return 'missing';
    if (low === 'confirming') return 'confirming';
    if (low === 'taken') return 'taken';
    if (low === 'doing') return 'doing';
    if (low === 'warning') return 'warning';
    if (low === 'uncertain') return 'UNCERTAIN';
    return 'waiting';
  };

  const steps: SOPStep[] = rawSteps.map((s: any, idx: number) => {
    const stepId = Number(s.step ?? s.id ?? idx + 1);
    const rawKindOrStatus = String(s.kind || s.status || 'waiting');
    const st = normalizeStatus(rawKindOrStatus);
    const atVal = s.t ?? s.done_s ?? null;
    const tookVal = s.took ?? s.duration_s ?? null;
    const detVal = s.detected ?? s.detected_pct ?? null;

    return {
      id: stepId,
      step: stepId,
      label: String(s.label ?? ''),
      st,
      kind: s.kind,
      status: s.status,
      at: atVal != null ? Number(atVal) : null,
      t: s.t != null ? Number(s.t) : null,
      took: tookVal != null ? Number(tookVal) : null,
      start_s: s.start_s != null ? Number(s.start_s) : null,
      done_s: s.done_s != null ? Number(s.done_s) : null,
      duration_s: s.duration_s != null ? Number(s.duration_s) : null,
      shown_at_s: s.shown_at_s != null ? Number(s.shown_at_s) : null,
      found_after_s: typeof s.found_after_s === 'boolean' ? s.found_after_s : undefined,
      det: typeof detVal === 'number' ? detVal : null,
      detected: typeof s.detected === 'number' ? s.detected : null,
      detected_pct: typeof s.detected_pct === 'number' ? s.detected_pct : null,
      in_order: typeof s.in_order === 'boolean' ? s.in_order : null,
      taken: s.kind === 'taken' || Boolean(s.taken),
      note: String(s.note || s.evidence || ''),
      evidence: s.evidence,
      text: s.text,
      color: s.color,
    };
  });

  const totalSteps = Number(data.steps_total ?? steps.length ?? 0);
  const stepsDoneCount = Number(data.steps_done ?? orderDone.length);
  const stepsProgress = totalSteps > 0 ? Math.round((stepsDoneCount / totalSteps) * 100) : 0;

  return {
    steps,
    sequence: orderDone,
    doing,
    totalSteps,
    stepsDoneCount,
    stepsProgress,
    isAnomaly,
    verdict,
  };
};
