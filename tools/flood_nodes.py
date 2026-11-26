"""SWMM 보고서(.rpt)의 Node Flooding Summary에서 월류 노드 이름을 뽑아 목록 파일로 저장.

사용법:
  python tools/flood_nodes.py <out.txt> <a.rpt> [<b.rpt> ...]

원본(관로 통합 전) 모델의 실행 결과에서 뽑은 목록을 build_model.py --keep-nodes 에 넘기면,
월류가 생기는 노드를 통합 때 지우지 않아 월류 위치·양이 원본과 같게 유지된다.
"""
import re, sys

sys.stdout.reconfigure(encoding='utf-8')


def flooded(rpt_path):
    txt = open(rpt_path, 'rb').read().decode('cp949', errors='replace')
    if 'Node Flooding Summary' not in txt:
        return {}
    sec = txt.split('Node Flooding Summary')[1].split('Outfall Loading Summary')[0]
    out = {}
    for line in sec.splitlines():
        t = line.split()
        if len(t) >= 7 and re.fullmatch(r'[\d.]+', t[1]) and ':' in t[4]:
            out[t[0]] = float(t[5]) * 1e3  # 10^6 ltr -> m3
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('dst'); ap.add_argument('rpts', nargs='+')
    ap.add_argument('--min-volume', type=float, default=50.0,
                    help='이 값(m3) 이상 월류한 노드만 목록에 넣음. 기본 50 (원본 월류량의 98%% 이상 포함)')
    a = ap.parse_args()
    dst, names = a.dst, set()
    for p in a.rpts:
        f = flooded(p)
        sel = {n for n, v in f.items() if v >= a.min_volume}
        print(f'{p}: 월류 노드 {len(f)}개, 총 {sum(f.values()):.0f} m3 -> {a.min_volume:g} m3 이상 {len(sel)}개')
        names |= sel
    with open(dst, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(sorted(names)) + '\n')
    print(f'-> {dst} ({len(names)}개)')
