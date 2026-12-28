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
        if video not in clips or not 0 <= a <= b < clips[video] or r['event_id'] in seen:
            raise ValueError('invalid event')
        if any(v == video and (a, b) == (x, y) for v, x, y in intervals):
            raise ValueError('duplicate playback')
        intervals.append((video, a, b))
        seen.add(r['event_id'])
        wrong, missing, occ, switches, fail = (int(r[k]) for k in FIELDS[8:13])
        # The longest runs consume distinct frames. Extra runs need their
        # threshold frames and, for adjacent runs of one kind, a separator.
        required = wrong + missing + occ + 5*max(0, switches-1) + 10*max(0, fail-1)
        wrong_runs = max(switches, int(wrong > 0))
        missing_runs = max(fail, int(missing > 0))
        separators = max(0, abs(wrong_runs - missing_runs) - 1 - occ)
        if (min(wrong, missing, occ, switches, fail) < 0
                or (wrong >= 5) != bool(switches) or (missing >= 10) != bool(fail)
                or required + separators > b-a+1):
            raise ValueError('inconsistent run counts')
        complete.append(r)
    return complete


def event_summary(rows):
    """Report counts and the fraction of distinct events with any failure."""
    lines = []
    for label, goal in COUNTS.items():
        group = [r for r in rows if r['condition'] == label]
        n = len(group)
        switches = sum(int(r['id_switches']) for r in group)
        failures = sum(int(r['failures']) for r in group)
        affected = sum(int(r['failures']) > 0 for r in group)
        result = f'{switches} | {failures} | {affected}/{n} ({affected/n:.1%})' if n else 'N/A | N/A | N/A'
        lines.append(f'{label} | {n}/{goal} | {result}')
    return lines


def table(path):
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    return '\n'.join(' | '.join(r) for r in [rows[0], ['---']*len(rows[0]), *rows[1:]])


def event_details(rows, durations):
    def cell(value):
        return ' '.join(value.splitlines()).replace('|', r'\|')

    lines = ['', '### 영상별 관찰 근거', '',
             '프레임은 0부터 시작하며 양끝을 포함한다. 영상 길이는 원본에서 잘라낸 평가 클립 기준이다. '
             'ID 전환은 연속 5프레임, 추적 실패는 연속 10프레임을 기준으로 따로 센다. '
             '한 사건에서 두 지표가 동시에 발생할 수 있다. [전체 검토표](events.csv)', '',
             '| 사건 | 영상 | 길이 | 프레임 | ID 전환 | 실패 구간 | 관찰 메모 |',
             '|---|---|---:|---|---:|---:|---|']
    for r in rows:
        seconds = durations[r['video']]
        if not 20 <= seconds <= 30:
            raise ValueError('expected 20–30 second clip: ' + r['video'])
        warning = '**초기 배경 적응 구간 포함** · ' if int(r['start_frame']) < 20 else ''
        lines.append(f"| {cell(r['event_id'])} | {cell(r['video'])} | {seconds:g}초 | "
                     f"{r['start_frame']}–{r['end_frame']} | {r['id_switches']} | "
                     f"{r['failures']} | {warning}{cell(r['notes'])} |")
    return lines


def save_events(rows, path):
    # A clean checkout has an empty local template and a published evaluation.
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            published = list(csv.DictReader(f))
        if rows == published:
            return
        if len(rows) < len(published):
            raise ValueError('incomplete review would replace published events')
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--events', default='local/events.csv')
    p.add_argument('--manifest', default='data/clips.csv')
    args = p.parse_args()
    with open(args.manifest, encoding='utf8') as f:
        manifest = list(csv.DictReader(f))
        clips = {r['video']: int(r['frames']) for r in manifest}
        durations = {r['video']: int(r['frames'])/float(r['fps']) for r in manifest}
    with open(args.events, encoding='utf-8-sig') as f:
        rows = validate(csv.DictReader(f), clips)
    lines = ['# 추적 및 재인식 실험', '', '## 사람이 확인한 사건', '',
             '실패율은 실패 구간이 하나 이상인 사건 수를 검토한 사건 수로 나눈 값이다. 미검토 조건은 N/A로 표시한다.', '',
             '조건 | 검토/목표 | ID 전환 | 실패 구간 | 실패 사건/검토 사건 (실패율)', '---|---|---|---|---']
    lines.extend(event_summary(rows))
    if rows:
        lines.extend(event_details(rows, durations))
    for name, title in [('rates', '실영상 자동 관측'), ('probes', '합성 정지·조명 대조 실험'), ('features', '등록 사진의 변형 실험')]:
        lines.extend(['', '## '+title, '', table('reports/'+name+'.csv')])
    lines.extend(['', Path('reports/discussion.md').read_text(encoding='utf8').strip(), ''])
    save_events(rows, Path('reports/events.csv'))
    Path('reports/analysis.md').write_text('\n'.join(lines), encoding='utf8')
    print(len(rows), 'reviewed')
