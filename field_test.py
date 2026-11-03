"""Scores the deployed model on real laptop-mic recordings.

Name each WAV after its ESC-50 class, e.g. keyboard_typing_01.wav,
door_wood_knock_02.wav, or silence_01.wav for a clip that should be gated.

    python field_test.py field_recordings/ https://<you>--whatsthissound-audioclassifier-inference.modal.run

Pass bar: the right class is in the top 3 for at least 70% of the clips,
and every silence clip comes back "quiet".
"""

import base64
import json
import re
import sys
import urllib.request
from pathlib import Path

PASS_TOP3 = 0.70


def classify(url: str, wav: Path) -> dict:
    body = json.dumps({"data": base64.b64encode(wav.read_bytes()).decode(), "mode": "lite"}).encode()
    req = urllib.request.Request(url, data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as res:
        return json.loads(res.read())


def main(folder: str, url: str) -> int:
    clips = sorted(Path(folder).glob("*.wav"))
    if not clips:
        print(f"no .wav files in {folder}")
        return 2

    hits = total = silence_ok = silence_total = 0
    for wav in clips:
        expected = re.sub(r"_\d+$", "", wav.stem)
        out = classify(url, wav)
        if expected == "silence":
            silence_total += 1
            ok = out.get("status") == "quiet"
            silence_ok += ok
            print(f"{'✓' if ok else '✗'} {wav.name:<32} -> {out.get('status')}")
            continue
        labels = [g["label"] for g in out.get("guesses", [])]
        ok = expected in labels
        hits += ok
        total += 1
        shown = ", ".join(f"{g['label']} {g['confidence']:.0%}" for g in out.get("guesses", []))
        print(f"{'✓' if ok else '✗'} {wav.name:<32} -> [{out.get('status')}] {shown}")

    rate = hits / total if total else 0.0
    print(f"\ntop-3 hit rate {hits}/{total} = {rate:.0%} (bar {PASS_TOP3:.0%})")
    print(f"silence gated {silence_ok}/{silence_total}")
    passed = rate >= PASS_TOP3 and silence_ok == silence_total
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
