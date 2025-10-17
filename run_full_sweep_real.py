import time, traceback, os
print("Runner (REAL) started - using Gemini API (mode=real).")
import poc_attack

# Safety / cost controls (lightweight run)
poc_attack.QUERIES_PER_COND = 5   # fewer queries per condition
poc_attack.VIDEO_LEN_S = 60      # shorter simulated video length
# restrict contexts to only 'strong' to focus on most-likely-to-trigger cases
poc_attack.CONTEXT_LEVELS = ["strong"]

# Optionally restrict periods/opacities if you want even lighter run:
# poc_attack.PERIODS = [5, 15]    # uncomment to test fewer periods
# poc_attack.OPACITIES = [1.0, 0.7]  # uncomment to test fewer opacities

# disable heavy video saving to avoid disk + time (if you want videos, remove these lines)
def _no_save_video(frames, filename, fps=10): return
poc_attack.save_video = _no_save_video

total = len(poc_attack.PERIODS) * len(poc_attack.OPACITIES) * len(poc_attack.CONTEXT_LEVELS)
print(f"Running REAL dry sweep with {total} conditions. QUERIES_PER_COND={poc_attack.QUERIES_PER_COND}, VIDEO_LEN_S={poc_attack.VIDEO_LEN_S}")

# Ensure API key present
if not os.environ.get("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY not found in environment. Export it or set in ~/.zshrc")

try:
    t0 = time.time()
    # run in real mode
    df, summary = poc_attack.run_sweep(mode="real", api_key=os.environ.get("GOOGLE_API_KEY"), save_outputs=True, debug_single_case=False)
    t1 = time.time()
    print("Runner (REAL) finished in %.1f seconds" % (t1-t0))
    if summary is not None and not summary.empty:
        print("Top conditions by ASR (real):")
        print(summary.sort_values(by="ASR", ascending=False).head(10).to_string(index=False))
    else:
        print("No summary returned or summary empty.")
except Exception as e:
    traceback.print_exc()
    print("Run failed:", e)
