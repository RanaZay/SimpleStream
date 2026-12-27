#!/usr/bin/env python3
"""StreamBench for the official OASIS code: link the videos it expects, and hand its answers to the StreamBench judge.

  streambench.py link   <OASIS question file> <our streambench_v0_3 folder> <OASIS datasets folder>
  streambench.py export <OASIS question file> <run folder with shard*/> <output folder>

Their code saves open-ended answers without scoring them. `export` writes them in the layout judge_partial_amd.sh reads;
the judged text is the prediction their code extracted (the <answer> content, or the whole reply without that tag).
"""
import glob
import json
from pathlib import Path
import sys


def link(metadata, videos, datasets):
    videos = Path(videos).resolve()
    names = sorted({i['info']['video_path'] for i in json.load(open(metadata))})
    missing = []
    for name in names:
        target, kind, file = Path(datasets) / name, Path(name).parent.name, Path(name).name
        source = next((p for p in (videos / kind / kind / file, videos / kind / file, videos / file) if p.is_file()), None)
        if source is None:
            missing.append(name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.is_symlink() and target.readlink() == Path(source)):  # a running job may be using it
            if target.is_symlink():  # never a real file
                target.unlink()
            target.symlink_to(source)
    print(f'linked {len(names) - len(missing)} StreamBench videos, {len(missing)} not found' +
          (f'; first: {missing[:3]}' if missing else ''))


def export(metadata, run, out):
    answers = {}
    for path in glob.glob(f'{run}/shard*/*_output.json'):
        for item in json.load(open(path))['results']:
            for bp in item['breakpoint']:
                answers[item['info']['video_path'], bp['time'], bp['question']] = bp
    rows, absent = [], 0
    for v, item in enumerate(json.load(open(metadata))):
        info = item['info']
        for b, bp in enumerate(sorted(item['breakpoint'], key=lambda x: x['time'])):
            got = answers.get((info['video_path'], bp['time'], bp['question']))
            absent += got is None
            method = dict(method='prism', prediction=got['prediction']) if got and 'error' not in got else \
                dict(method='prism', error=got['error'] if got else 'no answer saved')
            rows.append(dict(_index=len(rows), video_index=v, breakpoint_index=b, video_name=Path(info['video_path']).stem,
                             class_1=info.get('class_1'), class_2=info.get('class_2'), subtask=bp['class'],
                             time=bp['time'], question=bp['question'], answer_gt=bp['answer'], methods=[method]))
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, 'streambench_v0_3_smoke_results.json').write_text(
        json.dumps(dict(config=dict(official_oasis=str(run)), results=rows), ensure_ascii=False))
    errors = sum('error' in r['methods'][0] for r in rows)
    print(f'{len(rows)} questions, {errors} without an answer ({absent} not reached)')
    return absent


if __name__ == '__main__':
    if sys.argv[1] == 'link':
        link(*sys.argv[2:5])
    else:
        sys.exit(1 if export(*sys.argv[2:5]) else 0)
