"""녹음 하나를 분석하는 데 걸리는 시간을 단계별로 잰다.

받아 적은 내용은 찍지 않는다. 시간과 글자 수만 낸다. 그대로 복사해 남에게
보여 줘도 진료 내용이 새지 않는다.

GPU 가 없는 기계(맥)는 받아 적는 정밀도와 스레드 수에 따라 속도가 크게 달라서,
조합을 돌려 보고 가장 빠른 것을 알려 준다.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import platform
import sys
import time
from pathlib import Path


def _time_transcription(job: dict, out) -> None:
    """한 조합을 따로 띄운 프로세스에서 잰다.

    한 프로세스에서 모델을 여러 번 바꿔 올리면 앞의 것이 비워지지 않고 쌓였다
    (조합 네 개에 10GB). 프로세스를 끝내는 것이 메모리를 확실히 돌려받는 방법이다.
    """
    from voice_ai import transcribe as t

    try:
        started = time.monotonic()
        recognizer = t.build_recognizer(
            "faster-whisper",
            model=Path(job["model"]),
            tokens=Path(),
            num_threads=job["threads"],
            device=job["device"],
            compute_type=job["compute_type"],
        )
        loaded = time.monotonic() - started
    except Exception as error:  # noqa: BLE001 - 이 기계가 못 쓰는 정밀도일 수 있다
        # 까닭은 보통 마지막 줄에 있다. 앞줄은 모델 경로다.
        lines = [line.strip() for line in str(error).splitlines() if line.strip()]
        out.put({"error": (lines[-1] if lines else type(error).__name__)[:90]})
        return

    audio = t.load_audio(Path(job["audio"]))
    laps = []
    chars = 0
    for _ in range(2):
        started = time.monotonic()
        chunks = recognizer.transcribe_packed(
            audio, job["turns"], min_chunk_duration=t.default_min_chunk("faster-whisper")
        )
        laps.append(time.monotonic() - started)
        chars = sum(len(chunk["raw_text"]) for chunk in chunks)
    out.put({"loaded": loaded, "laps": laps, "chars": chars})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="단계별 처리 시간을 잰다")
    parser.add_argument("audio", type=Path, help="녹음 파일")
    parser.add_argument("--speakers", type=int, default=2, help="말한 사람 수 (기본 2)")
    parser.add_argument("--device", default=os.environ.get("VOICE_DEVICE", "auto"))
    parser.add_argument("--compute-types", default="int8,float32", help="돌려 볼 정밀도 (쉼표로 구분)")
    parser.add_argument("--threads", default="4,8", help="돌려 볼 스레드 수 (쉼표로 구분)")
    parser.add_argument("--timeout", type=int, default=1800, help="조합 하나에 기다릴 시간(초)")
    args = parser.parse_args(argv)
    # 몇 분씩 걸리는 일이라, 파일이나 tee 로 받을 때도 줄마다 바로 보이게 한다.
    sys.stdout.reconfigure(line_buffering=True)

    from voice_ai import transcribe as t
    from voice_ai.pipeline import Settings

    settings = Settings.from_env()
    thread_counts = [int(n) for n in args.threads.split(",") if n.strip()]
    compute_types = [c.strip() for c in args.compute_types.split(",") if c.strip()]

    print(f"기계: {platform.platform()} | {platform.machine()} | 코어 {os.cpu_count()}개 | 파이썬 {platform.python_version()}")
    print(f"모델: {settings.model.name} | 장치: {args.device}")

    started = time.monotonic()
    audio = t.load_audio(args.audio)
    seconds = len(audio) / t.SAMPLE_RATE
    print(f"녹음: {seconds:.0f}초 (읽는 데 {time.monotonic() - started:.1f}초)")
    print()

    print("[1] 화자분리")
    diarize_best: tuple[float, int] | None = None
    turns = None
    for threads in thread_counts:
        started = time.monotonic()
        turns = t.diarize(
            audio,
            segmentation_model=settings.segmentation,
            embedding_model=settings.embedding,
            num_speakers=args.speakers,
            num_threads=threads,
        )
        took = time.monotonic() - started
        print(f"  스레드 {threads:>2}: {took:6.1f}초  (말 구간 {len(turns)}개)")
        if diarize_best is None or took < diarize_best[0]:
            diarize_best = (took, threads)
    if not turns:
        print("말소리를 찾지 못했습니다. 다른 녹음으로 해 보세요.", file=sys.stderr)
        return 1
    print()

    print("[2] 받아 적기 (같은 녹음을 두 번. 첫 번은 준비 시간이 섞인다)")
    print(f"  {'정밀도':<10}{'스레드':>4}{'모델 올리기':>10}{'첫 번':>8}{'둘째 번':>8}{'글자 수':>8}")
    transcribe_best: tuple[float, str, int] | None = None
    spawn = multiprocessing.get_context("spawn")
    for compute_type in compute_types:
        for threads in thread_counts:
            out = spawn.Queue()
            job = {
                "model": str(settings.model),
                "audio": str(args.audio),
                "turns": turns,
                "threads": threads,
                "device": args.device,
                "compute_type": compute_type,
            }
            worker = spawn.Process(target=_time_transcription, args=(job, out))
            worker.start()
            try:
                result = out.get(timeout=args.timeout)
            except Exception:  # noqa: BLE001 - 시간 초과이거나 프로세스가 죽었다
                result = {"error": f"{args.timeout}초 안에 끝나지 않았거나 도중에 죽었습니다"}
                worker.kill()
            worker.join()
            if "error" in result:
                print(f"  {compute_type:<12}{threads:>6}   쓸 수 없음: {result['error']}")
                continue
            laps = result["laps"]
            print(f"  {compute_type:<12}{threads:>6}{result['loaded']:>13.1f}초{laps[0]:>8.1f}초{laps[1]:>9.1f}초{result['chars']:>10}")
            if transcribe_best is None or laps[1] < transcribe_best[0]:
                transcribe_best = (laps[1], compute_type, threads)
    print()

    if transcribe_best is None or diarize_best is None:
        print("받아 적기를 한 번도 끝내지 못했습니다.", file=sys.stderr)
        return 1

    took, compute_type, threads = transcribe_best
    total = diarize_best[0] + took
    print("[3] 정리")
    print(f"  가장 빠른 조합: 정밀도 {compute_type}, 스레드 {threads}")
    print(f"  한 건 처리: 화자분리 {diarize_best[0]:.0f}초 + 받아 적기 {took:.0f}초 = {total:.0f}초"
          f"  (녹음 길이의 {total / seconds:.2f}배)")
    print(f"  맞대기 모델을 켜면 받아 적기가 한 번 더 돈다: 약 {total + took:.0f}초 (녹음 길이의 {(total + took) / seconds:.2f}배)")
    print()
    print("  env 파일에 넣을 값:")
    print(f"    VOICE_THREADS={threads}")
    print(f"    VOICE_COMPUTE_TYPE={compute_type}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
