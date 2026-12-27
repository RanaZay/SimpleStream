#!/usr/bin/env python3
"""Link our flat StreamingBench videos (sample_N_real.mp4) into the folders the OASIS question file expects
(sample_N/video.mp4). Links only; no video is copied, renamed or changed.

  link_streamingbench.py <OASIS question file> <our questions_real.json> <our videos folder> <OASIS datasets folder>

A link is made only when both question files ask the same questions about that video, so a matching name alone is not
trusted. Videos that cannot be linked are listed: their eval.py would skip them without a message.
"""
import collections
import json
import os
from pathlib import Path
import re
import sys


def norm(text):
    return re.sub(r'[^a-z0-9]+', ' ', str(text).lower()).strip()


def main():
    theirs_path, ours_path, videos, datasets = sys.argv[1:5]
    videos = Path(videos).resolve()
    ours = collections.defaultdict(set)
    for entry in json.load(open(ours_path)):
        ours[os.path.basename(entry['video_path'])].update(norm(q['question']) for q in entry['questions'])
    linked, problems = 0, []
    for item in json.load(open(theirs_path)):
        target = Path(datasets) / item['info']['video_path']
        name = f'{target.parent.name}_real.mp4'
        # An earlier setup linked this whole folder to our videos; remove that link, or we would write inside them.
        if target.parent.parent.is_symlink():
            target.parent.parent.unlink()
        asked = [norm(b['question']) for b in item['breakpoint']]
        same = sum(q in ours.get(name, ()) for q in asked)
        if (videos / name).is_file() and 2 * same > len(asked):
            target.parent.mkdir(parents=True, exist_ok=True)
            if not (target.is_symlink() and target.readlink() == videos / name):  # a running job may be using it
                if target.is_symlink():  # never a real file
                    target.unlink()
                target.symlink_to(videos / name)
            linked += 1
            continue
        best = max(ours, key=lambda n: sum(q in ours[n] for q in asked))
        score = sum(q in ours[best] for q in asked)
        reason = 'no such file' if not (videos / name).is_file() else f'only {same} of {len(asked)} questions agree'
        problems.append(f'  {target.parent.name}: {reason}; {len(asked)} questions; closest is {best} ({score} the same)')
    print(f'linked {linked} videos whose questions agree with ours; {len(problems)} not linked')
    print('\n'.join(problems[:20]))


if __name__ == '__main__':
    main()
