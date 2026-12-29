import { DetectionBox } from '../types';

/**
 * Normalizes sop_sequence detections (box_original in source pixels) into 0-100% canvas coordinates.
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
