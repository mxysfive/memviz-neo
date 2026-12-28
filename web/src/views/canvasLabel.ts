// Measure the actual font (including fallback glyphs) and leave a hard
// clip inside the painted block even at fractional DPR or deep zoom.
export function blockLabel(
  ctx: CanvasRenderingContext2D, text: string,
  x: number, y: number, w: number, h: number, outline = false,
) {
  const available = w - 12;
  if (available < 18 || h < 13 || !text) return;
  if (ctx.measureText(text).width > available) {
    const chars = Array.from(text);
    let lo = 0, hi = chars.length;
    while (hi - lo > 1) {
      const mid = (hi + lo) >>> 1;
      if (ctx.measureText(chars.slice(0, mid).join("") + "…").width <= available) lo = mid;
      else hi = mid;
    }
    if (!lo) return;
    text = chars.slice(0, lo).join("") + "…";
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(x + 2, y + 1, w - 4, h - 2);
  ctx.clip();
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  if (outline) {
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(10,10,11,0.7)";
    ctx.strokeText(text, x + 6, y + h / 2);
  }
  ctx.fillText(text, x + 6, y + h / 2);
  ctx.restore();
}
