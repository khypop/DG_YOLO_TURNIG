"""
YOLO 학습 결과 대시보드 (Ultralytics)

실행:
    python dashboard.py

    경로(결과 폴더, 데이터, 학습 코드)와 포트는 같은 폴더의 config.py 에서 정한다.

지원 task: detect, segment, pose, obb, classify
- 혼동행렬·클래스별 수치·conf 곡선은 가중치로 검증을 한 번 돌려서 얻고,
  <실험폴더>/dash_val/metrics_<split>_<가중치>.json 에 저장해 다음부터는 바로 읽는다.
"""
import base64
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

import config

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng", ".mpo"}
TRAIN_KEYS = ["task", "model", "data", "epochs", "imgsz", "batch", "freeze", "patience",
              "optimizer", "lr0", "lrf", "device", "workers", "pretrained", "seed"]
KIND_LABEL = {"box": "Box", "mask": "Mask", "pose": "Pose"}
COLORS = {"p": "#2563eb", "r": "#ea580c", "f1": "#16a34a", "train": "#2563eb", "val": "#ea580c",
          "test": "#16a34a"}
METRICS = {}            # 검증 결과를 메모리에도 들고 있는다 (키: 실험폴더|split|data)
CM_CONF = 0.25          # 혼동행렬을 만들 때 쓰는 conf (ultralytics predict 기본값)
SPLIT = "val"           # 평가에 쓰는 데이터 (항상 val)
CACHE_VERSION = 3       # 캐시 형식이 바뀌면 올린다


# ================================================================ 파일 읽기
def read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def img_src(path):
    """이미지를 브라우저에 바로 넣을 수 있는 data URL로"""
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    ext = os.path.splitext(path)[1].lstrip(".").lower().replace("jpg", "jpeg")
    return f"data:image/{ext};base64,{data}"


def pick_weights(run_dir, prefer="best"):
    """사용할 가중치 파일 이름. prefer 가 없으면 다른 쪽으로"""
    order = ["best.pt", "last.pt"] if prefer == "best" else ["last.pt", "best.pt"]
    for name in order:
        if os.path.isfile(os.path.join(run_dir, "weights", name)):
            return name
    return None


def read_snapshot(run_dir):
    """turning.py 가 남긴 snapshot.json (train_id, epoch, final). 없으면 빈 dict"""
    path = os.path.join(run_dir, "snapshot.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def run_epoch(run_dir):
    """이 폴더의 모델이 몇 번째 epoch 까지 학습한 것인지"""
    snap = read_snapshot(run_dir)
    if snap.get("epoch"):
        return int(snap["epoch"])
    results = read_results(run_dir)
    if results is not None and len(results):
        return int(results["epoch"].iloc[-1])
    m = re.search(r"(\d+)$", os.path.basename(run_dir))
    return int(m.group(1)) if m else None


def find_runs(root, max_depth=5):
    """root 아래에서 weights/best.pt 나 last.pt 가 있는 폴더를 찾아 상대 경로 목록으로 (최근 것 먼저)"""
    if not root or not os.path.isdir(root):
        return []
    found = []
    root = os.path.abspath(root)
    for cur, dirs, _ in os.walk(root):
        depth = os.path.relpath(cur, root).count(os.sep)
        if depth >= max_depth:
            dirs[:] = []
        if pick_weights(cur) and os.path.isfile(os.path.join(cur, "args.yaml")):
            found.append(cur)
            dirs[:] = []           # 실험 폴더 안쪽은 더 내려가지 않는다
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "weights"]
    found.sort(key=os.path.getmtime, reverse=True)
    return [os.path.relpath(p, root) for p in found]


def read_script_notes(path):
    """학습 코드에서 `이름=값,  # 설명` 의 설명을 모은다"""
    notes = {}
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*(\w+)\s*=\s*[^#]+#\s*(.+)", line)
                if m:
                    notes[m.group(1)] = m.group(2).strip()
    return notes


def read_results(run_dir):
    path = os.path.join(run_dir, "results.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


# ================================================================ 데이터셋 정보
def resolve_dataset(data, task):
    """ultralytics 와 같은 방식으로 데이터셋 경로를 푼다. 다운로드는 하지 않는다"""
    from ultralytics.data.utils import check_cls_dataset, check_det_dataset
    if task == "classify":
        if not os.path.isdir(data):
            raise FileNotFoundError(f"분류 데이터 폴더가 없습니다: {data}")
        d = dict(check_cls_dataset(data))
        d["name"] = os.path.basename(os.path.normpath(data))
        return d
    if not os.path.isfile(data):
        raise FileNotFoundError(f"데이터 yaml 을 찾을 수 없습니다: {data}")
    d = dict(check_det_dataset(data, autodownload=False))
    for k, v in read_yaml(data).items():      # name, url, description 같은 부가 정보
        d.setdefault(k, v)
    if not d.get("name"):
        d["name"] = os.path.basename(os.path.dirname(os.path.abspath(data)))
    return d


def list_images(src):
    """split 값(폴더, 목록 txt, 리스트)에서 이미지 경로 목록"""
    if not src:
        return []
    if isinstance(src, (list, tuple)):
        return [p for s in src for p in list_images(s)]
    src = str(src)
    if os.path.isdir(src):
        return [os.path.join(c, f) for c, _, fs in os.walk(src) for f in fs
                if os.path.splitext(f)[1].lower() in IMG_EXT]
    if os.path.isfile(src) and src.endswith(".txt"):
        base = os.path.dirname(src)
        with open(src, encoding="utf-8") as f:
            return [os.path.normpath(os.path.join(base, l.strip()) if l.strip().startswith(".") else l.strip())
                    for l in f if l.strip()]
    return []


def dataset_stats(d, task, nc):
    """split 별 이미지 수와 클래스별 개수(박스 수 또는 분류 이미지 수)"""
    from ultralytics.data.utils import img2label_paths
    stats = {}
    for split in ("train", "val", "test"):
        src = d.get(split)
        if not src:
            continue
        counts = np.zeros(nc, dtype=int)
        if task == "classify":
            names = d.get("names", {})
            name_to_id = {v: k for k, v in names.items()}
            n_img = 0
            for cls in os.listdir(src):
                p = os.path.join(src, cls)
                if os.path.isdir(p):
                    k = len([f for f in os.listdir(p) if os.path.splitext(f)[1].lower() in IMG_EXT])
                    n_img += k
                    if cls in name_to_id and name_to_id[cls] < nc:
                        counts[name_to_id[cls]] += k
        else:
            imgs = list_images(src)
            n_img = len(imgs)
            for lp in img2label_paths(imgs):
                if os.path.isfile(lp):
                    with open(lp, encoding="utf-8") as f:
                        for line in f:
                            parts = line.split()
                            if parts and parts[0].isdigit() and int(parts[0]) < nc:
                                counts[int(parts[0])] += 1
        stats[split] = {"images": n_img, "counts": counts.tolist()}
    return stats


# ================================================================ 검증
def get_metrics(run_dir, data, split, weights="best.pt", force=False, with_cm=True):
    """가중치 파일로 검증한 결과. 캐시가 같은 가중치·data·split 이면 캐시를 읽는다
    with_cm=False 면 conf 0.25 혼동행렬용 두 번째 검증을 건너뛴다 (비교 화면용)"""
    wpath = os.path.join(run_dir, "weights", weights)
    stem = os.path.splitext(weights)[0]
    stamp = os.path.getmtime(wpath)
    mem_key = f"{run_dir}|{split}|{data}|{stem}"
    cache = os.path.join(run_dir, "dash_val", f"metrics_{split}_{stem}.json")

    m = None
    if not force:
        if mem_key in METRICS and METRICS[mem_key]["stamp"] == stamp:
            m = METRICS[mem_key]
        elif os.path.isfile(cache):
            with open(cache, encoding="utf-8") as f:
                c = json.load(f)
            if c.get("stamp") == stamp and c.get("data") == data and c.get("version") == CACHE_VERSION:
                m = c
    if m is not None and (not with_cm or m.get("cm_done")):
        METRICS[mem_key] = m
        return m

    import torch
    from ultralytics import YOLO

    model = YOLO(wpath)
    device = 0 if torch.cuda.is_available() else "cpu"
    if m is None:
        task = model.task
        r = model.val(data=data, split=split, device=device,
                      workers=0,      # 대시보드 안에서는 프로세스를 따로 띄우지 않는다
                      plots=True,     # 혼동행렬 값을 채우려면 필요
                      verbose=False, project=run_dir, name=f"dash_val_{stem}", exist_ok=True)
        m = {"version": CACHE_VERSION, "stamp": stamp, "data": data, "split": split, "task": task,
             "weights": weights, "names": [model.names[i] for i in range(len(model.names))],
             "cm": r.confusion_matrix.matrix.tolist(), "cm_conf": None, "cm_done": task == "classify"}
        if task == "classify":
            m["top1"], m["top5"] = float(r.top1), float(r.top5)
        else:
            m["idx"] = [int(i) for i in r.ap_class_index]
            m["nt"] = [int(x) for x in r.nt_per_class] if getattr(r, "nt_per_class", None) is not None else None
            m["kinds"] = {}
            for kind, attr in (("box", "box"), ("mask", "seg"), ("pose", "pose")):
                b = getattr(r, attr, None)
                if b is None or not len(b.p):
                    continue
                m["kinds"][kind] = {
                    "p": b.p.tolist(), "r": b.r.tolist(), "ap50": b.ap50.tolist(), "ap": b.ap.tolist(),
                    "mp": float(b.mp), "mr": float(b.mr), "map50": float(b.map50), "map": float(b.map),
                    "px": np.round(b.px, 4).tolist(),
                    "p_curve": np.round(b.p_curve, 4).tolist(), "r_curve": np.round(b.r_curve, 4).tolist(),
                }

    if with_cm and not m["cm_done"]:
        # 검증 기본 conf(0.001)로 만든 혼동행렬은 아주 약한 예측까지 오탐지로 센다.
        # 실제 사용 기준(CM_CONF)으로 한 번 더 검증해 혼동행렬만 가져온다.
        r_cm = model.val(data=data, split=split, conf=CM_CONF, device=device, workers=0, plots=True,
                         verbose=False, project=run_dir, name=f"dash_val_cm_{stem}", exist_ok=True)
        m["cm"], m["cm_conf"], m["cm_done"] = r_cm.confusion_matrix.matrix.tolist(), CM_CONF, True

    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(m, f)
    METRICS[mem_key] = m
    return m


# ================================================================ 화면 조각
def card(num, title, *children):
    return html.Section(className="card", id=f"s{num}", children=[
        html.H2([html.Span(str(num), className="num"), title]), *[c for c in children if c is not None]])


def error_card(num, title, e):
    return card(num, title, html.Div(f"이 항목을 만들지 못했습니다: {e}", className="err"))


def table(header, rows, highlight=None, scroll=False):
    """highlight: {행 번호: 'good' | 'bad'}"""
    highlight = highlight or {}
    t = html.Table(className="tbl", children=[
        html.Thead(html.Tr([html.Th(h) for h in header])),
        html.Tbody([html.Tr([html.Td(c) for c in row], className=highlight.get(i, ""))
                    for i, row in enumerate(rows)]),
    ])
    return html.Div(t, className="scroll") if scroll else t


def kpi(label, value, note=""):
    return html.Div(className="kpi", children=[
        html.Div(label, className="kpi-label"),
        html.Div(f"{value:.3f}", className="kpi-value"),
        html.Div(note, className="kpi-note")])


def fig_layout(fig, height=380):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=50, r=20, t=40, b=40),
                      legend=dict(orientation="h", y=1.1, x=0), font=dict(size=13))
    return fig


def f3(x):
    return f"{x:.3f}"


# ---------------------------------------------------------------- 1. 데이터셋
def section_dataset(d, stats, m):
    names = m["names"]
    task = m["task"]
    unit = "이미지" if task == "classify" else "라벨"
    rows = [["이름", d.get("name") or "-"]]
    if d.get("url"):
        rows.append(["출처", html.A(d["url"], href=d["url"], target="_blank")])
    rows += [["task", task], ["클래스 수", f"{len(names)}개"]]
    for split, s in stats.items():
        rows.append([f"{split}", f"{s['images']:,}장  ({unit} {sum(s['counts']):,}개)"])

    fig = go.Figure([go.Bar(name=split, x=names, y=s["counts"], marker_color=COLORS[split])
                     for split, s in stats.items()])
    fig.update_layout(barmode="group", yaxis_title=f"{unit} 수")
    fig.update_xaxes(tickangle=-40 if len(names) > 8 else 0)

    desc = d.get("description")
    return card(1, "데이터셋",
        html.Div(className="grid2", children=[
            html.Div([
                table(["항목", "내용"], rows),
                html.P(desc, className="hint") if desc else None,
                html.H4("클래스 목록"),
                html.Div(className="chips", children=[html.Span(f"{i} {n}", className="chip")
                                                      for i, n in enumerate(names)]),
            ]),
            html.Div([html.H4(f"클래스별 {unit} 수"), dcc.Graph(figure=fig_layout(fig, 380))]),
        ]))


# ---------------------------------------------------------------- 2. 학습 설정
def best_epoch(results, task):
    """ultralytics 의 best.pt 기준과 같은 fitness 로 가장 좋은 epoch"""
    if task == "classify":
        col = "metrics/accuracy_top1"
        return int(results.loc[results[col].idxmax(), "epoch"]) if col in results else None
    suffix = {"segment": "(M)", "pose": "(P)"}.get(task, "(B)")
    c50, c95 = f"metrics/mAP50{suffix}", f"metrics/mAP50-95{suffix}"
    if c50 not in results or c95 not in results:
        return None
    fit = 0.1 * results[c50] + 0.9 * results[c95]
    return int(results.loc[fit.idxmax(), "epoch"])


def section_train(args, results, notes, task, run_dir, weights):
    keys = [k for k in TRAIN_KEYS if k in args]
    header = ["설정", "값"] + (["설명"] if notes else [])
    rows = [[k, str(args.get(k))] + ([notes.get(k, "")] if notes else []) for k in keys]

    snap = read_snapshot(run_dir)
    info = []
    if results is not None:
        ran = len(results)
        if snap and not snap.get("final"):
            info.append(f"학습 도중 저장한 폴더: epoch {ran} / {args.get('epochs')}")
        else:
            info.append(f"실제 학습한 epoch: {ran} / {args.get('epochs')}")
            if ran < int(args.get("epochs", ran)):
                info.append(f"patience={args.get('patience')} 조건으로 조기 종료")
        be = best_epoch(results, task)
        if weights == "best.pt" and be:
            info.append(f"사용한 가중치: best.pt (epoch {be})")
        else:
            info.append(f"사용한 가중치: {weights} (epoch {ran})")
        if "time" in results:
            info.append(f"학습 시간 {results['time'].iloc[-1] / 60:.1f}분")

    all_rows = [[k, str(v)] for k, v in args.items()]
    return card(2, "학습 설정",
        table(header, rows),
        html.P(" · ".join(info), className="hint") if info else None,
        html.Details([html.Summary("args.yaml 전체 보기"), table(["설정", "값"], all_rows, scroll=True)]))


# ---------------------------------------------------------------- 3. 전체 성능
def section_overall(m, kind):
    if m["task"] == "classify":
        return card(3, "전체 성능",
            html.Div(className="kpis two", children=[
                kpi("Top-1 정확도", m["top1"], "1순위 예측이 맞은 비율"),
                kpi("Top-5 정확도", m["top5"], "5순위 안에 정답이 있는 비율")]))
    k = m["kinds"][kind]
    rows = [[KIND_LABEL[n], f3(v["mp"]), f3(v["mr"]), f3(v["map50"]), f3(v["map"])]
            for n, v in m["kinds"].items()]
    return card(3, f"전체 성능 ({KIND_LABEL[kind]})",
        html.Div(className="kpis", children=[
            kpi("Precision", k["mp"], "잡은 것 중 맞은 비율"),
            kpi("Recall", k["mr"], "실제 중 찾아낸 비율"),
            kpi("mAP50", k["map50"], "IoU 0.5 기준"),
            kpi("mAP50-95", k["map"], "IoU 0.5~0.95 평균")]),
        table(["지표", "Precision", "Recall", "mAP50", "mAP50-95"], rows))


# ---------------------------------------------------------------- 4. 클래스별 성능
def cls_per_class(m):
    """분류: 혼동행렬에서 클래스별 Precision, Recall"""
    cm = np.array(m["cm"], dtype=float)          # [예측, 정답]
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    rec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    return pd.DataFrame({"class": m["names"], "val 수": cm.sum(0).astype(int), "P": prec, "R": rec})


def section_class(m, kind):
    if m["task"] == "classify":
        df = cls_per_class(m)
        key, header = "R", ["class", "val 수", "Precision", "Recall"]
        df = df.sort_values(key, ascending=False).reset_index(drop=True)
        rows = [[r["class"], r["val 수"], f3(r.P), f3(r.R)] for _, r in df.iterrows()]
    else:
        k = m["kinds"][kind]
        names = m["names"]
        df = pd.DataFrame({
            "class": [names[i] for i in m["idx"]],
            "val 수": [m["nt"][i] for i in m["idx"]] if m.get("nt") else ["-"] * len(m["idx"]),
            "P": k["p"], "R": k["r"], "mAP50": k["ap50"], "mAP50-95": k["ap"]})
        key, header = "mAP50-95", ["class", "val 수", "P", "R", "mAP50", "mAP50-95"]
        df = df.sort_values(key, ascending=False).reset_index(drop=True)
        rows = [[r["class"], r["val 수"], f3(r.P), f3(r.R), f3(r.mAP50), f3(r[key])]
                for _, r in df.iterrows()]

    n = len(df)
    best, worst = df.iloc[0], df.iloc[-1]
    fig = go.Figure(go.Bar(x=df[key], y=df["class"], orientation="h",
                           marker_color=["#16a34a" if i == 0 else "#dc2626" if i == n - 1 else "#94a3b8"
                                         for i in range(n)]))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=key, range=[0, 1])
    title = "클래스별 성능" + ("" if m["task"] == "classify" else f" ({KIND_LABEL[kind]})")
    return card(4, title,
        html.Div(className="grid2", children=[
            html.Div([
                table(header, rows, {0: "good", n - 1: "bad"}, scroll=n > 15),
                html.P(["가장 잘된 클래스: ", html.B(best["class"]), f" ({key} {best[key]:.3f})", html.Br(),
                        "가장 안 된 클래스: ", html.B(worst["class"]), f" ({key} {worst[key]:.3f})"],
                       className="hint"),
            ]),
            dcc.Graph(figure=fig_layout(fig, max(380, 26 * n + 80))),
        ]))


# ---------------------------------------------------------------- 5. 혼동행렬
def section_confusion(m, run_dir):
    has_bg = m["task"] != "classify"
    names = m["names"] + (["background"] if has_bg else [])
    cm = np.array(m["cm"], dtype=float)           # [예측, 정답]
    nc = len(m["names"])
    col = cm.sum(0)
    norm = np.divide(cm, col, out=np.zeros_like(cm), where=col > 0)

    show_text = len(names) <= 20
    fig = go.Figure(go.Heatmap(
        z=norm, x=names, y=names, colorscale="Blues", zmin=0, zmax=1,
        text=np.round(norm, 2) if show_text else None, texttemplate="%{text}" if show_text else None,
        customdata=cm, hovertemplate="정답 %{x}<br>예측 %{y}<br>비율 %{z:.2f} (%{customdata:.0f}개)<extra></extra>"))
    fig.update_xaxes(title="정답 (True)", tickangle=-40)
    fig.update_yaxes(title="예측 (Predicted)", autorange="reversed")
    size = min(900, max(520, 34 * len(names) + 160))

    pairs = [(norm[i, j], names[j], names[i], int(cm[i, j]))
             for i in range(nc) for j in range(nc) if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    blocks = [html.Div([html.H4("서로 헷갈린 클래스 (상위 8)"),
                        table(["정답", "예측", "비율", "개수"],
                              [[t, p, f"{v:.2f}", c] for v, t, p, c in pairs[:8]])])]
    if has_bg:
        miss = [(norm[nc, j], names[j], int(cm[nc, j]), int(col[j])) for j in range(nc) if col[j] > 0]
        miss.sort(reverse=True)
        fp = [(int(cm[i, nc]), names[i]) for i in range(nc) if cm[i, nc] > 0]
        fp.sort(reverse=True)
        blocks.append(html.Div([
            html.H4("배경으로 놓친 비율 (미탐지)"),
            table(["class", "놓친 비율", "놓침 / 전체"], [[n, f"{v:.2f}", f"{c} / {t}"] for v, n, c, t in miss],
                  scroll=len(miss) > 12),
            html.H4("배경을 물체로 잘못 잡은 수 (오탐지)"),
            table(["class", "개수"], [[n, c] for c, n in fp[:8]]),
        ]))

    stem = os.path.splitext(m.get("weights", "best.pt"))[0]
    folder = f"dash_val_cm_{stem}" if has_bg else f"dash_val_{stem}"
    png = img_src(os.path.join(run_dir, folder, "confusion_matrix_normalized.png"))
    note = "세로는 예측, 가로는 정답. 각 열을 정답 개수로 나눈 비율"
    if m.get("cm_conf") is not None:
        note += f". conf {m['cm_conf']} 이상인 예측만 사용, 박스가 IoU 0.5 이상 겹치면 같은 물체로 봄"
    return card(5, "혼동행렬",
        html.P(note, className="hint"),
        dcc.Graph(figure=fig_layout(fig, size)),
        html.Div(className="grid2", children=blocks),
        html.Details([html.Summary("ultralytics 원본 그림 보기"), html.Img(src=png, className="img")]) if png else None)


# ---------------------------------------------------------------- 6. 학습 곡선
def loss_pairs(results):
    """train/xxx 와 val/xxx 가 짝으로 있는 loss 이름"""
    train = [c[6:] for c in results.columns if c.startswith("train/")]
    return [n for n in train if f"val/{n}" in results.columns], \
           [n for n in train if f"val/{n}" not in results.columns]


def overfit_text(results, pairs):
    if not pairs:
        return None, "val loss 가 기록되지 않아 과적합을 판단할 수 없습니다."
    if len(results) < 3:
        return None, "epoch 가 너무 적어 과적합을 판단하기 어렵습니다."
    val = sum(results[f"val/{n}"] for n in pairs)
    train = sum(results[f"train/{n}"] for n in pairs)
    best_i, last = int(val.values.argmin()), len(results) - 1
    if best_i < last and val.iloc[last] > val.iloc[best_i] * 1.03 and train.iloc[last] < train.iloc[best_i]:
        return "bad", (f"과적합 의심: train loss 는 계속 줄지만 val loss 는 epoch {int(results['epoch'].iloc[best_i])}"
                       f"에서 가장 낮고 그 뒤로 {(val.iloc[last] / val.iloc[best_i] - 1) * 100:.1f}% 올라감")
    if best_i == last:
        return "good", "과적합 징후 없음: 마지막 epoch 까지 val loss 가 계속 감소. epochs 를 늘리면 더 좋아질 여지가 있음"
    return "good", f"과적합 징후 약함: val loss 최저는 epoch {int(results['epoch'].iloc[best_i])}, 이후 변화가 작음"


def section_curves(results, run_dir):
    if results is None:
        return card(6, "학습 곡선", html.P("results.csv 가 없습니다.", className="hint"))
    x = results["epoch"]
    pairs, only_train = loss_pairs(results)
    losses = pairs + only_train
    cols = min(3, max(1, len(losses)))
    rows_n = -(-len(losses) // cols) if losses else 1
    fig = make_subplots(rows=rows_n, cols=cols, subplot_titles=losses or ["loss 없음"],
                        horizontal_spacing=0.06, vertical_spacing=0.14)
    for i, n in enumerate(losses):
        r, c = i // cols + 1, i % cols + 1
        fig.add_scatter(x=x, y=results[f"train/{n}"], name="train", legendgroup="train", showlegend=i == 0,
                        line=dict(color=COLORS["train"]), row=r, col=c)
        if n in pairs:
            fig.add_scatter(x=x, y=results[f"val/{n}"], name="val", legendgroup="val", showlegend=i == 0,
                            line=dict(color=COLORS["val"]), row=r, col=c)
    fig_layout(fig, 260 * rows_n + 60)

    mcols = [c for c in results.columns if c.startswith("metrics/")]
    mfig = go.Figure([go.Scatter(x=x, y=results[c], name=c[8:], mode="lines+markers") for c in mcols])
    mfig.update_xaxes(title="epoch")
    mfig.update_yaxes(range=[0, 1.02])

    cls, text = overfit_text(results, pairs)
    png = img_src(os.path.join(run_dir, "results.png"))
    return card(6, "학습 곡선",
        html.H4("loss (train / val)"),
        dcc.Graph(figure=fig),
        html.P(text, className=f"verdict {cls or 'none'}"),
        html.H4("검증 지표"),
        dcc.Graph(figure=fig_layout(mfig, 360)) if mcols else None,
        html.Details([html.Summary("results.png 보기"), html.Img(src=png, className="img")]) if png else None)


# ---------------------------------------------------------------- 7. conf 비교
def section_conf(m, kind):
    if m["task"] == "classify":
        return card(7, "conf 기준 비교",
                    html.P("분류 모델은 conf 기준으로 박스를 거르지 않아 이 항목이 없습니다.", className="hint"))
    names = m["names"]
    return card(7, f"conf 기준 비교 ({KIND_LABEL[kind]})",
        html.Div(className="controls", children=[
            html.Label("대상 클래스"),
            dcc.Dropdown(id="conf-target", options=[{"label": names[i], "value": i} for i in m["idx"]],
                         value=[], multi=True, placeholder="비우면 전체 평균", style={"minWidth": "320px"}),
            html.Label("conf 값"),
            dcc.Input(id="conf1", type="number", value=0.25, min=0, max=1, step=0.05),
            dcc.Input(id="conf2", type="number", value=0.5, min=0, max=1, step=0.05),
            dcc.Input(id="conf3", type="number", value=0.75, min=0, max=1, step=0.05),
        ]),
        html.Div(id="conf-body"))


# ================================================================ epoch 비교
def default_compare(root, runs):
    """비교 기본 선택: 가장 최근 학습(train_id)에서 나온 폴더들, 없으면 run_숫자 폴더들"""
    groups = {}
    for r in runs:
        tid = read_snapshot(os.path.join(root, r)).get("train_id")
        if tid:
            groups.setdefault(tid, []).append(r)
    if groups:
        sel = groups[max(groups)]
    else:
        sel = [r for r in runs if re.search(r"run_\d+$", r)] or runs[:5]
    return sorted(sel, key=lambda r: run_epoch(os.path.join(root, r)) or 0)


def build_compare(root, runs, data_override, split, kind, force):
    """선택한 폴더들을 각 시점의 last.pt 로 검증해 나란히 비교"""
    hide = {"display": "none"}
    if not runs or len(runs) < 2:
        return html.Div("비교할 실험 폴더를 2개 이상 골라 주세요.", className="err"), [], None, hide

    items = []
    for r in runs:
        run_dir = os.path.join(root, r)
        args = read_yaml(os.path.join(run_dir, "args.yaml"))
        data = (data_override or "").strip().strip('"') or str(args.get("data", ""))
        weights = pick_weights(run_dir, "last")
        try:
            resolve_dataset(data, args.get("task", "detect"))
            m = get_metrics(run_dir, data, split, weights, force=force, with_cm=False)
        except Exception as e:
            return html.Div(f"{r}: {e}", className="err"), [], None, hide
        items.append({"run": r, "dir": run_dir, "epoch": run_epoch(run_dir), "weights": weights, "m": m})

    tasks = {it["m"]["task"] for it in items}
    if len(tasks) > 1:
        return html.Div(f"task 가 서로 다른 실험은 비교할 수 없습니다: {', '.join(tasks)}", className="err"), \
            [], None, hide
    task = tasks.pop()
    items.sort(key=lambda it: it["epoch"] or 0)
    names = items[0]["m"]["names"]
    labels = [f"{it['run']} (ep {it['epoch']})" for it in items]

    kinds = list(items[0]["m"].get("kinds", {}))
    if kinds and kind not in kinds:
        kind = kinds[-1] if task in ("segment", "pose") else kinds[0]
    kind_opts = [{"label": KIND_LABEL[k], "value": k} for k in kinds]
    kind_style = {} if len(kinds) > 1 else hide

    # ---- 1. 요약 표
    if task == "classify":
        cols = [("Top-1", "top1"), ("Top-5", "top5")]
        vals = [[it["m"]["top1"], it["m"]["top5"]] for it in items]
        main_i = 0
    else:
        cols = [("Precision", "mp"), ("Recall", "mr"), ("mAP50", "map50"), ("mAP50-95", "map")]
        vals = [[it["m"]["kinds"][kind][k] for _, k in cols] for it in items]
        main_i = 3
    main_name = cols[main_i][0]
    best_row = int(np.argmax([v[main_i] for v in vals]))
    rows = []
    for i, (it, v) in enumerate(zip(items, vals)):
        diff = "" if i == 0 else v[main_i] - vals[i - 1][main_i]
        diff_cell = "-" if diff == "" else html.Span(f"{diff:+.3f}", className="up" if diff >= 0 else "down")
        rows.append([it["run"], it["epoch"], it["weights"], *[f3(x) for x in v], diff_cell])
    title_kind = "" if task == "classify" else f" ({KIND_LABEL[kind]})"
    c1 = card(1, "요약 비교" + title_kind,
        html.P("각 폴더의 last.pt (그 시점까지 학습한 모델) 로 같은 데이터를 검증한 결과", className="hint"),
        table(["실험", "epoch", "가중치", *[c for c, _ in cols], f"{main_name} 변화 (이전 대비)"], rows,
              {best_row: "good"}),
        html.P(["가장 좋은 시점: ", html.B(labels[best_row]), f"  ({main_name} {vals[best_row][main_i]:.3f})"],
               className="hint"))

    # ---- 2. epoch 에 따른 변화
    x = [it["epoch"] for it in items]
    fig = go.Figure([go.Scatter(x=x, y=[v[j] for v in vals], name=c, mode="lines+markers+text",
                                text=[f"{v[j]:.3f}" for v in vals], textposition="top center")
                     for j, (c, _) in enumerate(cols)])
    fig.update_xaxes(title="epoch", tickvals=x)
    fig.update_yaxes(range=[0, 1.05])
    c2 = card(2, "epoch 에 따른 변화" + title_kind, dcc.Graph(figure=fig_layout(fig, 420)))

    # ---- 3. 클래스별 변화
    if task == "classify":
        per = [cls_per_class(it["m"])["R"].tolist() for it in items]
        metric = "Recall"
    else:
        per = []
        for it in items:
            mm = it["m"]
            row = [np.nan] * len(names)
            for k, ci in enumerate(mm["idx"]):
                row[ci] = mm["kinds"][kind]["ap"][k]
            per.append(row)
        metric = "mAP50-95"
    z = np.array(per, dtype=float).T                       # [클래스, 시점]
    hfig = go.Figure(go.Heatmap(z=z, x=labels, y=names, colorscale="Blues", zmin=0, zmax=1,
                                text=np.round(z, 2), texttemplate="%{text}" if len(names) <= 30 else None,
                                hovertemplate="%{y}<br>%{x}<br>" + metric + " %{z:.3f}<extra></extra>"))
    hfig.update_yaxes(autorange="reversed")
    change = z[:, -1] - z[:, 0]
    order = [i for i in np.argsort(-np.nan_to_num(change, nan=-9)) if not np.isnan(change[i])]
    up = [[names[i], f3(z[i, 0]), f3(z[i, -1]), html.Span(f"{change[i]:+.3f}", className="up")]
          for i in order[:5] if change[i] > 0]
    down = [[names[i], f3(z[i, 0]), f3(z[i, -1]), html.Span(f"{change[i]:+.3f}", className="down")]
            for i in order[::-1][:5] if change[i] < 0]
    c3 = card(3, f"클래스별 변화 ({metric})",
        dcc.Graph(figure=fig_layout(hfig, max(380, 28 * len(names) + 120))),
        html.Div(className="grid2", children=[
            html.Div([html.H4(f"가장 많이 오른 클래스 ({labels[0]} → {labels[-1]})"),
                      table(["class", "처음", "마지막", "변화"], up) if up else html.P("없음", className="hint")]),
            html.Div([html.H4("떨어진 클래스"),
                      table(["class", "처음", "마지막", "변화"], down) if down else html.P("없음", className="hint")]),
        ]))

    # ---- 4. 학습 곡선 위 저장 시점
    longest = max(items, key=lambda it: it["epoch"] or 0)
    results = read_results(longest["dir"])
    if results is None:
        c4 = card(4, "학습 곡선과 저장 시점", html.P("results.csv 가 없습니다.", className="hint"))
    else:
        pairs, _ = loss_pairs(results)
        lfig = make_subplots(rows=1, cols=2, subplot_titles=["loss 합계", "검증 지표"], horizontal_spacing=0.08)
        if pairs:
            lfig.add_scatter(x=results["epoch"], y=sum(results[f"train/{n}"] for n in pairs), name="train loss",
                             line=dict(color=COLORS["train"]), row=1, col=1)
            lfig.add_scatter(x=results["epoch"], y=sum(results[f"val/{n}"] for n in pairs), name="val loss",
                             line=dict(color=COLORS["val"]), row=1, col=1)
        for c in [c for c in results.columns if c.startswith("metrics/")]:
            lfig.add_scatter(x=results["epoch"], y=results[c], name=c[8:], row=1, col=2)
        for e in x:
            for col in (1, 2):
                lfig.add_vline(x=e, line=dict(color="#94a3b8", dash="dash"), row=1, col=col)
        cls_, text = overfit_text(results, pairs)
        c4 = card(4, "학습 곡선과 저장 시점",
            html.P(f"{longest['run']} 의 results.csv. 점선이 비교하는 저장 시점", className="hint"),
            dcc.Graph(figure=fig_layout(lfig, 440).update_layout(legend=dict(y=-0.15, yanchor="top"))),
            html.P(text, className=f"verdict {cls_ or 'none'}"))

    return [c1, c2, c3, c4], kind_opts, kind, kind_style


# ================================================================ 앱
DETAIL_NAV = [("s1", "데이터셋"), ("s2", "학습 설정"), ("s3", "전체 성능"), ("s4", "클래스별"),
              ("s5", "혼동행렬"), ("s6", "학습 곡선"), ("s7", "conf 비교")]
COMPARE_NAV = [("s1", "요약"), ("s2", "epoch 변화"), ("s3", "클래스별 변화"), ("s4", "학습 곡선")]


def build_app(root, data_override, script):
    """root, data_override, script 는 config.py 에서 온다"""
    root = os.path.abspath(root)
    data_override = (data_override or "").strip().strip('"')
    app = Dash(__name__, title="YOLO 학습 결과 대시보드", suppress_callback_exceptions=True)
    app.index_string = app.index_string.replace("</head>", STYLE + "</head>")

    app.layout = html.Div([
        html.Header(className="top", children=[
            html.H1("YOLO 학습 결과"),
            dcc.Tabs(id="tab", value="detail", className="tabs", children=[
                dcc.Tab(label="상세 보기", value="detail", className="tab", selected_className="tab-on"),
                dcc.Tab(label="epoch 비교", value="compare", className="tab", selected_className="tab-on"),
            ]),
            html.Nav(id="nav", className="nav"),
        ]),
        html.Div(className="bar", children=[
            html.Div([html.Label("결과 폴더 (config.py)"), html.Div(root, className="pathtxt", title=root)]),
            html.Div(id="run-box", children=[html.Label("실험"),
                     dcc.Dropdown(id="run", clearable=False, style={"minWidth": "260px"})]),
            html.Div(id="cmp-box", style={"display": "none"}, children=[html.Label("비교할 실험"),
                     dcc.Dropdown(id="cmp-runs", multi=True, style={"minWidth": "420px"})]),
            html.Div([html.Label("데이터 (config.py)"),
                      html.Div(data_override or "각 실험의 args.yaml 값", className="pathtxt")]),
            html.Div(id="kind-box", style={"display": "none"}, children=[html.Label("지표"),
                     dcc.RadioItems(id="kind", options=[], value="box", inline=True)]),
            html.Button("목록 새로고침", id="refresh", className="btn light"),
            html.Button("검증 다시 실행", id="revalidate", className="btn"),
        ]),
        html.Main(dcc.Loading(html.Div(id="report"), type="circle")),
        dcc.Store(id="mkey"),
    ])

    @app.callback(Output("run", "options"), Output("run", "value"),
                  Output("cmp-runs", "options"), Output("cmp-runs", "value"), Input("refresh", "n_clicks"))
    def update_runs(_):
        runs = find_runs(root)
        cmp_opts = sorted(runs, key=lambda r: (run_epoch(os.path.join(root, r)) or 0, r))
        return runs, (runs[0] if runs else None), cmp_opts, default_compare(root, runs) if runs else []

    @app.callback(Output("nav", "children"), Output("run-box", "style"), Output("cmp-box", "style"),
                  Input("tab", "value"))
    def switch_tab(tab):
        hide = {"display": "none"}
        nav = COMPARE_NAV if tab == "compare" else DETAIL_NAV
        links = [html.A(t, href=f"#{i}") for i, t in nav]
        return links, (hide if tab == "compare" else {}), ({} if tab == "compare" else hide)

    @app.callback(Output("report", "children"), Output("mkey", "data"),
                  Output("kind", "options"), Output("kind", "value"), Output("kind-box", "style"),
                  Input("tab", "value"), Input("run", "value"), Input("cmp-runs", "value"),
                  Input("kind", "value"), Input("revalidate", "n_clicks"))
    def build_report(tab, run, cmp_runs, kind, n):
        return make_report(tab, run, cmp_runs, SPLIT, kind)

    def make_report(tab, run, cmp_runs, split, kind):
        hide = {"display": "none"}
        force = ctx.triggered_id == "revalidate"
        if tab == "compare":
            out, kind_opts, kind, kind_style = build_compare(root, cmp_runs, data_override,
                                                             split, kind, force)
            return out, None, kind_opts, kind, kind_style

        if not run:
            msg = f"'{root}' 아래에 weights 폴더(best.pt 또는 last.pt)와 args.yaml 이 있는 실험 폴더가 없습니다."
            return html.Div(msg, className="err"), None, [], None, hide
        run_dir = os.path.join(root, run)
        args = read_yaml(os.path.join(run_dir, "args.yaml"))
        task = args.get("task", "detect")
        data = data_override or str(args.get("data", ""))
        weights = pick_weights(run_dir, "best")

        try:
            d = resolve_dataset(data, task)
        except Exception as e:
            return html.Div(f"{e}  →  config.py 의 DATA_PATH 에 올바른 경로를 넣어 주세요.", className="err"), \
                None, [], None, hide

        try:
            m = get_metrics(run_dir, data, split, weights, force=force)
        except Exception as e:
            return html.Div(f"검증 실패: {e}", className="err"), None, [], None, hide

        kinds = list(m.get("kinds", {}))
        # 실험을 바꾸면 그 task 의 대표 지표로 (segment → Mask, pose → Pose)
        if kinds and (kind not in kinds or ctx.triggered_id in (None, "run", "tab")):
            kind = kinds[-1] if task in ("segment", "pose") else kinds[0]
        kind_opts = [{"label": KIND_LABEL[k], "value": k} for k in kinds]
        kind_style = {} if len(kinds) > 1 else hide

        cache = os.path.join(run_dir, "dash_val", f"dataset_{split}.json")
        stats = None
        if os.path.isfile(cache):
            with open(cache, encoding="utf-8") as f:
                c = json.load(f)
            stats = c["stats"] if c.get("data") == data else None
        if stats is None:
            stats = dataset_stats(d, task, len(m["names"]))
            with open(cache, "w", encoding="utf-8") as f:
                json.dump({"data": data, "stats": stats}, f)

        results = read_results(run_dir)
        notes = read_script_notes(script)
        sections = [
            (1, "데이터셋", lambda: section_dataset(d, stats, m)),
            (2, "학습 설정", lambda: section_train(args, results, notes, task, run_dir, weights)),
            (3, "전체 성능", lambda: section_overall(m, kind)),
            (4, "클래스별 성능", lambda: section_class(m, kind)),
            (5, "혼동행렬", lambda: section_confusion(m, run_dir)),
            (6, "학습 곡선", lambda: section_curves(results, run_dir)),
            (7, "conf 기준 비교", lambda: section_conf(m, kind)),
        ]
        out = []
        for num, title, fn in sections:
            try:
                out.append(fn())
            except Exception as e:      # 한 항목이 실패해도 나머지는 보여 준다
                out.append(error_card(num, title, e))
        mem_key = f"{run_dir}|{split}|{data}|{os.path.splitext(weights)[0]}"
        return out, {"key": mem_key, "kind": kind}, kind_opts, kind, kind_style

    @app.callback(Output("conf-body", "children"),
                  Input("mkey", "data"), Input("conf-target", "value"),
                  Input("conf1", "value"), Input("conf2", "value"), Input("conf3", "value"))
    def update_conf(mk, target, c1, c2, c3):
        if not mk or mk["key"] not in METRICS:
            return no_update
        m = METRICS[mk["key"]]
        k = m["kinds"][mk["kind"]]
        rows_sel = [m["idx"].index(i) for i in (target or []) if i in m["idx"]] or list(range(len(m["idx"])))
        px = np.array(k["px"])
        p = np.array(k["p_curve"])[rows_sel].mean(0)
        r = np.array(k["r_curve"])[rows_sel].mean(0)
        f1 = 2 * p * r / (p + r + 1e-16)
        best = int(f1.argmax())

        confs = [c for c in (c1, c2, c3) if c is not None]
        rows = []
        for c in confs:
            pc, rc = float(np.interp(c, px, p)), float(np.interp(c, px, r))
            rows.append([f"{c:.2f}", f3(pc), f3(rc), f3(2 * pc * rc / (pc + rc + 1e-16))])

        fig = go.Figure([
            go.Scatter(x=px, y=p, name="Precision", line=dict(color=COLORS["p"])),
            go.Scatter(x=px, y=r, name="Recall", line=dict(color=COLORS["r"])),
            go.Scatter(x=px, y=f1, name="F1", line=dict(color=COLORS["f1"], dash="dot")),
        ])
        for c in confs:
            fig.add_vline(x=c, line=dict(color="#64748b", dash="dash"), annotation_text=f"{c:.2f}")
        fig.update_xaxes(title="conf", range=[0, 1])
        fig.update_yaxes(range=[0, 1.02])

        return html.Div(className="grid2", children=[
            html.Div([
                table(["conf", "Precision", "Recall", "F1"], rows),
                html.P([f"F1 이 가장 높은 conf = {px[best]:.2f} (P {p[best]:.3f}, R {r[best]:.3f})", html.Br(),
                        "conf 를 올리면 Precision 은 오르고 Recall 은 떨어집니다. 놓치면 안 되는 용도면 "
                        "Recall 을, 잘못 잡으면 곤란한 용도면 Precision 을 우선해 고릅니다."], className="hint"),
            ]),
            dcc.Graph(figure=fig_layout(fig, 380)),
        ])

    return app


STYLE = """<style>
body{margin:0;background:#f4f6f9;font-family:'Pretendard','Malgun Gothic',sans-serif;color:#1f2937}
.top{position:sticky;top:0;z-index:20;background:#111827;color:#fff;padding:12px 28px;
     display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.top h1{font-size:19px;margin:0 12px 0 0}
.top a{color:#cbd5e1;text-decoration:none;font-size:14px}.top a:hover{color:#fff}
.bar{background:#fff;border-bottom:1px solid #e2e8f0;padding:12px 28px;display:flex;gap:16px;
     align-items:flex-end;flex-wrap:wrap}
.bar label{display:block;font-size:12px;color:#64748b;margin-bottom:4px}
.pathtxt{font-size:13px;background:#f1f5f9;border:1px solid #e2e8f0;border-radius:6px;padding:8px 10px;
         max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.btn.light{background:#e2e8f0;color:#1f2937}.btn.light:hover{background:#cbd5e1}
.btn{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:9px 14px;cursor:pointer;font-size:14px}
.btn:hover{background:#1d4ed8}
main{max-width:1280px;margin:0 auto;padding:22px}
.card{background:#fff;border-radius:12px;padding:22px 26px;margin-bottom:22px;box-shadow:0 1px 3px rgba(0,0,0,.08);
      scroll-margin-top:70px}
.card h2{font-size:19px;margin:0 0 16px;display:flex;align-items:center;gap:10px}
.card h4{margin:18px 0 8px;font-size:15px;color:#374151}
.num{background:#2563eb;color:#fff;border-radius:50%;width:28px;height:28px;display:inline-flex;
     align-items:center;justify-content:center;font-size:14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:26px}
@media(max-width:1000px){.grid2{grid-template-columns:1fr}}
.tbl{border-collapse:collapse;width:100%;font-size:14px}
.tbl th{background:#f1f5f9;text-align:left;padding:8px 10px;border-bottom:2px solid #e2e8f0;position:sticky;top:0}
.tbl td{padding:7px 10px;border-bottom:1px solid #eef2f7;word-break:break-all}
.tbl tr.good td{background:#dcfce7}.tbl tr.bad td{background:#fee2e2}
.scroll{max-height:460px;overflow:auto}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{background:#e0e7ff;color:#3730a3;border-radius:14px;padding:4px 10px;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:16px}
.kpis.two{grid-template-columns:repeat(2,1fr)}
.kpi{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:14px 16px}
.kpi-label{font-size:13px;color:#64748b}.kpi-value{font-size:30px;font-weight:700;margin:4px 0}
.kpi-note{font-size:12px;color:#94a3b8}
.hint{color:#475569;font-size:14px;line-height:1.7}
.verdict{padding:10px 14px;border-radius:8px;font-size:14px}
.verdict.good{background:#dcfce7;color:#166534}.verdict.bad{background:#fee2e2;color:#991b1b}
.verdict.none{background:#f1f5f9;color:#475569}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.controls .dash-input-container{width:130px;flex:0 0 130px}
details{margin-top:12px}summary{cursor:pointer;color:#2563eb;font-size:14px}
.img{max-width:100%;margin-top:10px;border:1px solid #e2e8f0;border-radius:8px}
.err{background:#fee2e2;color:#991b1b;padding:14px;border-radius:8px}
.tabs{display:flex;gap:4px}
.tab{background:transparent!important;color:#cbd5e1!important;border:0!important;padding:6px 14px!important;
     border-radius:6px!important;font-size:14px;cursor:pointer;white-space:nowrap;width:auto!important}
.tab-on{background:#2563eb!important;color:#fff!important}
.nav{display:flex;gap:18px;margin-left:12px}
.up{color:#15803d;font-weight:600}.down{color:#b91c1c;font-weight:600}
</style>"""


if __name__ == "__main__":
    build_app(config.RESULTS_DIR, config.DATA_PATH, config.TRAIN_SCRIPT).run(debug=False, port=config.PORT)
