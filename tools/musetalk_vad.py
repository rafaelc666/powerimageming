#!/mnt/hd1/_IA/venvs/airllm/bin/python
"""VAD: detecta segmentos de voz no áudio usando ffmpeg silencedetect."""
import sys, json, subprocess, re

def detect_silence(audio_path, noise_thresh=-35, min_silence=0.3):
    """Retorna lista de (start, end) em segundos com voz ativa."""
    cmd = [
        "ffmpeg", "-i", audio_path,
        "-af", f"volume=10dB,silencedetect=noise={noise_thresh}dB:d={min_silence}",
        "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stderr = result.stderr
    silences = []
    for m in re.finditer(r"silence_start:\s*([\d.]+)", stderr):
        silences.append(("start", float(m.group(1))))
    for m in re.finditer(r"silence_end:\s*([\d.]+)", stderr):
        silences.append(("end", float(m.group(1))))
    if not silences:
        return [(0.0, 1e9)]
    segments = []
    cur_start = 0.0
    i = 0
    while i < len(silences):
        if silences[i][0] == "start":
            seg_end = silences[i][1]
            if cur_start < seg_end - 0.05:
                segments.append((cur_start, seg_end))
            i += 1
            if i < len(silences) and silences[i][0] == "end":
                cur_start = silences[i][1]
                i += 1
            else:
                break
        else:
            i += 1
    if cur_start > 0:
        segments.append((cur_start, 1e9))
    return segments if segments else [(0.0, 1e9)]

def main():
    audio = sys.argv[1]
    out_json = sys.argv[2]
    segs = detect_silence(audio)
    result = {"segments": [[s, e] for s, e in segs], "audio": audio}
    with open(out_json, "w") as f:
        json.dump(result, f)
    print(f"VAD: {len(segs)} segmentos de voz detectados")
    for s, e in segs:
        print(f"  {s:.2f}s - {e:.2f}s")

if __name__ == "__main__":
    main()