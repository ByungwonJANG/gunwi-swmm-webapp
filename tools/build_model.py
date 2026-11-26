"""PCSWMM에서 내보낸 군위 EPA SWMM inp -> 웹앱용 경량 inp.

사용법:
  python tools/build_model.py data/models/군위_당초.inp models/gunwi_base --keep-nodes data/ledger/model_nodes_in_ledger.txt

하는 일
1. 한글이 들어간 이름(노드·관로·곡선·우량계·강우 시계열)을 ASCII로 바꾼다 (PySWMM이 cp949 이름을 못 읽음).
2. 같은 단면·조도·낙차 없는 연속 관로를 하나로 합친다 (20m 분할 해제).
   - 하수도대장 맨홀(--keep-nodes), 분기·합류, 펌프 연결 노드는 남긴다.
   - 중간 관저고가 시종점 직선에서 --merge-tol(m) 넘게 벗어나면 그 노드를 남긴다.
3. 소유역은 원본 그대로 둔다 (개수·매개변수·RouteTo 유지). 출구 노드가 통합으로 지워졌으면
   통합 관로의 양끝 중 가까운 노드로 재연결한다.
4. 그 밖의 섹션(OPTIONS, 방류구, 펌프, 저류지, 곡선, 강우 시계열 등)은 이름만 바꿔 그대로 둔다.
   TAGS(하천 측점 등)는 inp에서 빼고 tags.csv로 저장한다.

출력: <out>.inp, <out>_name_map.csv, <out>_merged.csv, <out>_subcatch_reconnect.csv, <out>_tags.csv
"""
import argparse, collections, csv, os, re, sys

sys.stdout.reconfigure(encoding='utf-8')

KO_TOKENS = [  # 긴 것부터 치환
    ('신안천펌프장연결', 'SACPS_C'), ('신안천펌프장연', 'SACPS_C'), ('위천펌프장연결', 'WCPS_C'),
    ('신안천펌프장', 'SACPS'), ('위천펌프장', 'WCPS'), ('신안천펌프', 'SACP'), ('위천펌프', 'WCP'),
    ('간이펌프장', 'GIPS'), ('간이펌프', 'GIP'), ('펌프장통로', 'PSTR'),
    ('산물우회', 'SMBP'), ('동서6길', 'DS6G'), ('동서길', 'DSG'), ('중앙1길', 'JA1G'),
    ('서부리', 'SBR'), ('물돌', 'MD'), ('하류연결', 'DSCON'), ('개거', 'OC'),
    ('높_', 'H_'), ('대_', 'D_'), ('연_', 'Y_'), ('톤/분', 'TPM'), ('톤', 'T'),
]
FIXED_NAMES = {  # 강우 시계열·우량계
    '군위': 'GUNWI', '설계': 'DESIGN', '2023년8월10일': 'OBS20230810', '24년7월8910일': 'OBS20240708',
    **{f'{y}년': f'T{y}' for y in (10, 20, 30, 50, 80, 100, 200)},
}
SECTION_ORDER = ['TITLE', 'OPTIONS', 'EVAPORATION', 'RAINGAGES', 'SUBCATCHMENTS', 'SUBAREAS', 'INFILTRATION',
                 'JUNCTIONS', 'OUTFALLS', 'STORAGE', 'CONDUITS', 'PUMPS', 'ORIFICES', 'WEIRS', 'OUTLETS',
                 'XSECTIONS', 'LOSSES', 'CONTROLS', 'INFLOWS', 'DWF', 'CURVES', 'TIMESERIES', 'REPORT',
                 'MAP', 'COORDINATES', 'VERTICES', 'POLYGONS', 'SYMBOLS']


def read_inp(path):
    secs, cur = collections.OrderedDict(), None
    for line in open(path, 'rb').read().decode('cp949').splitlines():
        s = line.strip()
        if s.startswith('[') and s.endswith(']'):
            cur = s[1:-1].upper(); secs[cur] = []; continue
        if cur is None or not s or s.startswith(';'):
            continue
        secs[cur].append(s.split(';')[0].split())
    return secs


def to_ascii(tok):
    if tok in FIXED_NAMES:
        return FIXED_NAMES[tok]
    out = tok
    for k, v in KO_TOKENS:
        out = out.replace(k, v)
    out = re.sub(r'\((\w+)\)', r'_\1', out).replace('/', '_')
    if any(ord(c) > 127 for c in out):
        raise ValueError(f'치환 규칙 누락: {tok} -> {out}')
    return out


def merge_conduits(J, C, X, LS, V, coords, elev, keep, tol):
    """유입1·유출1, 앞뒤 관 단면·조도 같고 낙차 없는 Junction을 지우고 관로를 합친다. C, J, X, LS, V 수정."""
    ins, outs = collections.defaultdict(list), collections.defaultdict(list)
    for n, r in C.items():
        outs[r[1]].append(n); ins[r[2]].append(n)

    def mergeable(node):
        if node not in J or node in keep or len(ins[node]) != 1 or len(outs[node]) != 1:
            return False
        p, q = ins[node][0], outs[node][0]
        if p == q or X[p][1:] != X[q][1:] or C[p][4] != C[q][4]:
            return False
        return abs(float(C[p][6]) - float(C[q][5])) < 1e-6

    cand = {n for n in J if mergeable(n)}
    chains = []
    for n, r in C.items():
        if r[1] in cand:
            continue
        ch, cur = [n], r[2]
        while cur in cand:
            ch.append(outs[cur][0]); cur = C[ch[-1]][2]
        chains.append(ch)
    assert sum(map(len, chains)) == len(C), '체인 구성 실패(순환 구조?)'

    def deviations(ch):
        z0 = elev[C[ch[0]][1]] + float(C[ch[0]][5])
        z1 = elev[C[ch[-1]][2]] + float(C[ch[-1]][6])
        L = sum(float(C[l][3]) for l in ch)
        out, s = [], 0.0
        for i in range(1, len(ch)):
            s += float(C[ch[i - 1]][3])
            z = elev[C[ch[i]][1]] + float(C[ch[i]][5])
            out.append(abs(z - (z0 + (z1 - z0) * s / L)))
        return out

    def split(ch):
        if len(ch) == 1:
            return [ch]
        d = deviations(ch)
        k = max(range(len(d)), key=d.__getitem__)
        return [ch] if d[k] <= tol else split(ch[:k + 1]) + split(ch[k + 1:])

    final = [part for ch in chains for part in split(ch)]
    used = set(C) - {l for ch in final if len(ch) > 1 for l in ch}
    rows, removed = [], {}
    newC, newX, newLS, newV = collections.OrderedDict(), {}, {}, collections.OrderedDict()
    for ch in final:
        first, last = C[ch[0]], C[ch[-1]]
        if len(ch) == 1:
            name = ch[0]
        else:  # 20m 분할 전 관 번호(# 앞)를 우선 사용
            stem = ch[0].split('#')[0]
            name = stem if (stem in ch or stem not in C) and stem not in used else ch[0]
            assert name not in used, f'통합 관로 이름 중복: {name}'
            used.add(name)
        length = sum(float(C[l][3]) for l in ch)
        row = list(first)
        row[2], row[3], row[6] = last[2], (f'{length:.3f}' if len(ch) > 1 else first[3]), last[6]
        newC[name] = [name] + row[1:]
        newX[name] = [name] + X[ch[0]][1:]
        if any(l in LS for l in ch):
            lf, ll = LS.get(ch[0]), LS.get(ch[-1])
            kavg = sum(float(LS[l][3]) for l in ch if l in LS)
            flap = 'YES' if any(LS.get(l, [0] * 5)[4] == 'YES' for l in ch) else 'NO'
            newLS[name] = [name, lf[1] if lf else '0', ll[2] if ll else '0',
                           f'{kavg:.4f}' if len(ch) > 1 else lf[3], flap]
        pts = []
        for i, l in enumerate(ch):
            if i:
                node = C[l][1]
                pts.append(tuple(coords[node])); removed[node] = name; del J[node]
            pts.extend(V.get(l, []))
        if pts:
            newV[name] = pts
        if len(ch) > 1:
            rows.append([name, len(ch), ' '.join(ch), ' '.join(C[l][1] for l in ch[1:]),
                         f'{length:.2f}', f'{max(deviations(ch)):.3f}'])
    for D, new in ((C, newC), (X, newX), (LS, newLS), (V, newV)):
        D.clear(); D.update(new)
    return rows, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out', help='출력 경로(확장자 없이)')
    ap.add_argument('--keep-nodes', nargs='+', default=[],
                    help='지우지 않을 노드 목록 파일들(원래 이름, 한 줄에 하나). 예: 대장 맨홀, 원본 월류 노드')
    ap.add_argument('--merge-tol', type=float, default=0.05)
    ap.add_argument('--keep-sub-area', type=float, default=5.0,
                    help='이 면적(ha) 이상 소유역이 연결된 노드는 지우지 않음 (산지 유역 등 큰 유입점)')
    a = ap.parse_args()
    S = read_inp(a.src)

    # 1) 이름 ASCII 변환 (TAGS 제외 모든 섹션의 토큰)
    nmap = {}
    for sec, rows in S.items():
        if sec == 'TAGS':
            continue
        for r in rows:
            for t in r:
                if any(ord(c) > 127 for c in t):
                    nmap[t] = to_ascii(t)
    dup = [v for v, c in collections.Counter(nmap.values()).items() if c > 1]
    assert not dup, f'변환 후 중복: {dup}'
    ascii_ids = {t for sec, rows in S.items() if sec != 'TAGS' for r in rows for t in r[:1]}
    clash = set(nmap.values()) & ascii_ids
    assert not clash, f'기존 이름과 충돌: {clash}'
    for sec, rows in S.items():
        if sec != 'TAGS':
            S[sec] = [[nmap.get(t, t) for t in r] for r in rows]
    tags = [[r[0], nmap.get(r[1], r[1]), r[1], ' '.join(r[2:])] for r in S.pop('TAGS', [])]

    # 2) 관로 통합
    J = collections.OrderedDict((r[0], r) for r in S.get('JUNCTIONS', []))
    elev = {r[0]: float(r[1]) for sec in ('JUNCTIONS', 'OUTFALLS', 'STORAGE') for r in S.get(sec, [])}
    C = collections.OrderedDict((r[0], r) for r in S['CONDUITS'])
    X = {r[0]: r for r in S['XSECTIONS']}
    LS = {r[0]: r for r in S.get('LOSSES', [])}
    V = collections.OrderedDict()
    for r in S.get('VERTICES', []):
        V.setdefault(r[0], []).append((r[1], r[2]))
    coords = {r[0]: (r[1], r[2]) for r in S['COORDINATES']}
    keep = set()
    for sec in ('PUMPS', 'ORIFICES', 'WEIRS', 'OUTLETS'):
        for r in S.get(sec, []):
            keep |= {r[1], r[2]}
    for path in a.keep_nodes:
        names = {nmap.get(l.strip(), l.strip()) for l in open(path, encoding='utf-8-sig') if l.strip()}
        print(f'  {os.path.basename(path)}: {len(names)}개 중 이 모델 Junction {len(names & set(J))}개, '
              f'새로 추가 {len((names & set(J)) - keep)}개 유지')
        keep |= names
    # 큰 소유역(>= --keep-sub-area ha)이 들어오는 노드는 유입 위치가 결과에 크게 영향 -> 유지
    big = {r[2] for r in S.get('SUBCATCHMENTS', []) if float(r[3]) >= a.keep_sub_area}
    print(f'  {a.keep_sub_area:g} ha 이상 소유역의 출구 노드 {len(big & set(J))}개 유지 (새로 추가 {len((big & set(J)) - keep)}개)')
    keep |= big
    n_node0, n_link0 = len(J), len(C)
    merged, removed = merge_conduits(J, C, X, LS, V, coords, elev, keep, a.merge_tol)

    # 3) 소유역 출구 재연결
    dist = lambda p, q: ((float(p[0]) - float(q[0])) ** 2 + (float(p[1]) - float(q[1])) ** 2) ** 0.5
    recon = []
    outfalls = {r[0] for r in S.get('OUTFALLS', [])}
    for r in S.get('SUBCATCHMENTS', []):
        o = r[2]
        if o in removed:
            link = removed[o]
            # 방류구로 바로 연결하면 유출이 관망을 거치지 않고 빠져나가므로 제외
            ends = [e for e in (C[link][1], C[link][2]) if e not in outfalls] or [C[link][2]]
            best = min(ends, key=lambda e: dist(coords[o], coords[e]))
            recon.append([r[0], o, best, link, f'{dist(coords[o], coords[best]):.1f}'])
            r[2] = best

    # 4) 쓰기
    S['JUNCTIONS'] = list(J.values())
    S['CONDUITS'] = list(C.values())
    S['XSECTIONS'] = [X[n] for n in C]
    S['LOSSES'] = [LS[n] for n in C if n in LS]
    S['VERTICES'] = [[n, x, y] for n, pts in V.items() for x, y in pts]
    S['COORDINATES'] = [r for r in S['COORDINATES'] if r[0] not in removed]
    S['TITLE'] = [['Gunwi', 'webapp', 'model', '(merged', 'conduits)', 'from', os.path.basename(a.src).encode('ascii', 'replace').decode()]]
    order = SECTION_ORDER + [s for s in S if s not in SECTION_ORDER]
    lines = []
    for sec in order:
        if not S.get(sec):
            continue
        lines.append(f'[{sec}]')
        lines += [' '.join(r) if sec == 'TITLE' else '  '.join(f'{t:<14}' for t in r).rstrip() for r in S[sec]]
        lines.append('')
    text = '\r\n'.join(lines) + '\r\n'
    text.encode('ascii')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    open(a.out + '.inp', 'w', encoding='ascii', newline='').write(text)

    def wcsv(suffix, header, rows):
        with open(f'{a.out}_{suffix}.csv', 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    wcsv('name_map', ['원래이름', '웹앱이름'], sorted(nmap.items()))
    wcsv('merged', ['통합관로', '구간수', '원본관로', '삭제노드', '총연장(m)', '중간관저고최대편차(m)'], merged)
    wcsv('subcatch_reconnect', ['소유역', '원래출구', '새출구', '통합관로', '거리(m)'], recon)
    wcsv('tags', ['구분', '웹앱이름', '원래이름', '태그'], tags)

    L = [float(r[3]) for r in C.values()]
    print(f'== {a.out}.inp')
    print(f'  이름 변환 {len(nmap)}개, 태그 {len(tags)}개 -> tags.csv')
    print(f'  Junction {n_node0} -> {len(J)}, 관로 {n_link0} -> {len(C)} (통합 {len(merged)}개, 삭제 노드 {len(removed)}개)')
    print(f'  총연장 {sum(L):.2f} m, <3m {sum(v < 3 for v in L)}개, 최소 {min(L):.2f} m')
    print(f'  소유역 {len(S.get("SUBCATCHMENTS", []))}개 유지, 출구 재연결 {len(recon)}개'
          + (f' (평균 {sum(float(r[4]) for r in recon) / len(recon):.1f} m, 최대 {max(float(r[4]) for r in recon):.1f} m)' if recon else ''))


if __name__ == '__main__':
    main()
