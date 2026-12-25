export const MAX_UPLOAD_MB = 40;
export const MAX_VIDEO_SECONDS = 20;
const VIDEO = /\.(mp4|mov|webm|mkv|avi|mpe?g|m4v)$/i;

/** Quick checks before upload. The server repeats all of them. */
export function videoProblem(file: { name: string; size: number }): string | null {
  if (!VIDEO.test(file.name)) return "That file type isn't supported. Use MP4, MOV, WebM, MKV, AVI or MPG.";
  if (file.size === 0) return "That file is empty.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `That file is over ${MAX_UPLOAD_MB} MB. Trim it and try again.`;
  return null;
}
