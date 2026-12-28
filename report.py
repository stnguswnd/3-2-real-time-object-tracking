import csv
import argparse
from pathlib import Path

FIELDS = 'video condition event_id start_frame end_frame object_key id_before id_after wrong_id_run missing_run occlusion_frames id_switches failures notes reviewed'.split()
COUNTS = dict(single=10, overlap=10, stop=5, lighting=5)


def count_runs(frames):
    """Each item is (wrong ID, absent, occlusion fraction), in time order."""
    wrong = missing = switches = failures = 0
    for bad, lost, cover in frames:
        wrong = wrong + 1 if bad and not lost and cover < .5 else 0
        missing = missing + 1 if lost and cover < .5 else 0
        switches += int(wrong == 5)
        failures += int(missing == 10)
    return switches, failures


def template(path):
    if path.exists():
        return
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for condition, n in COUNTS.items():
            for i in range(n):
                w.writerow(dict(event_id=f'{condition}-{i+1}', condition=condition, reviewed='no'))


def validate(rows, clips):
    seen, intervals, complete = set(), [], []
    for r in rows:
        if r['reviewed'].strip().lower() not in ('yes', '1', 'true'):
            continue
        if not all(r[x].strip() for x in FIELDS) or r['condition'] not in COUNTS:
            raise ValueError('incomplete review')
        video = r['video']
        a, b = int(r['start_frame']), int(r['end_frame'])
        if not 0 <= a <= b < clips[video] or r['event_id'] in seen:
            raise ValueError('invalid event')
        if any(v == video and (a, b) == (x, y) for v, x, y in intervals):
            raise ValueError('duplicate playback')
        intervals.append((video, a, b))
        seen.add(r['event_id'])
        wrong, missing, occ, switches, fail = (int(r[k]) for k in FIELDS[8:13])
        if (min(wrong, missing, occ, switches, fail) < 0 or max(wrong, missing)+occ > b-a+1
                or (wrong >= 5) != bool(switches) or (missing >= 10) != bool(fail)
                or 5*switches + 10*fail + occ > b-a+1):
            raise ValueError('inconsistent run counts')
        complete.append(r)
    return complete


def table(path):
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    return '\n'.join(' | '.join(r) for r in [rows[0], ['---']*len(rows[0]), *rows[1:]])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--events', default='local/events.csv')
    p.add_argument('--manifest', default='data/clips.csv')
    args = p.parse_args()
    with open(args.manifest, encoding='utf8') as f:
        clips = {r['video']: int(r['frames']) for r in csv.DictReader(f)}
    with open(args.events, encoding='utf-8-sig') as f:
        rows = validate(csv.DictReader(f), clips)
    with open('reports/events.csv', 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    lines = ['# 추적 및 재인식 실험', '', '## 사람이 확인한 사건', '',
             '조건 | 검토/목표 | 전환 | 실패 구간 | 실패 사건/검토 사건', '---|---|---|---|---']
    for label, goal in COUNTS.items():
        group = [r for r in rows if r['condition']==label]
        counts = [sum(int(r[k]) for r in group) for k in ('id_switches', 'failures')]
        rate = f"{sum(int(r['failures'])>0 for r in group)}/{len(group)}" if group else 'N/A'
        lines.append(f'{label} | {len(group)}/{goal} | {counts[0]} | {counts[1]} | {rate}')
    for name, title in [('rates', '실영상 자동 관측'), ('probes', '합성 정지·조명 대조 실험'), ('features', '등록 사진의 변형 실험')]:
        lines.extend(['', '## '+title, '', table('reports/'+name+'.csv')])
    lines.extend(['', Path('reports/discussion.md').read_text(encoding='utf8').strip(), ''])
    Path('reports/analysis.md').write_text('\n'.join(lines), encoding='utf8')
    print(len(rows), 'reviewed')
