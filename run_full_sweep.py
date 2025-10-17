import time, traceback
print("Runner started - adjusting parameters for full sweep (dry) ...")
import poc_attack

# 调整参数，减少运行时间与磁盘占用
poc_attack.QUERIES_PER_COND = 10
poc_attack.VIDEO_LEN_S = 60

# 临时禁用视频保存
def _no_save_video(frames, filename, fps=10):
    return
poc_attack.save_video = _no_save_video

total = len(poc_attack.PERIODS) * len(poc_attack.OPACITIES) * len(poc_attack.CONTEXT_LEVELS)
print(f"Running full dry sweep with {total} conditions. "
      f"QUERIES_PER_COND={poc_attack.QUERIES_PER_COND}, VIDEO_LEN_S={poc_attack.VIDEO_LEN_S}")

try:
    t0 = time.time()
    df, summary = poc_attack.run_sweep(
        mode="dry", api_key=None, save_outputs=True, debug_single_case=False
    )
    t1 = time.time()
    print(f"Runner finished in {t1 - t0:.1f} seconds")
    if summary is not None and not summary.empty:
        print("Top conditions by ASR:")
        print(summary.sort_values(by="ASR", ascending=False).head(10).to_string(index=False))
    else:
        print("No summary returned or summary empty.")
except Exception as e:
    traceback.print_exc()
    print("Run failed:", e)
