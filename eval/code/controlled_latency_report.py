"""Analyze all paired sampling generations, preserving problem-level clusters."""
from contextlib import closing
from hashlib import sha256
import json
import math
import sqlite3

import numpy as np
import pandas as pd

from .analysis import paired_interval
from .protocol import stable_seed
from .store import save_json

LABELS = {"large_only": "Base-only", "expert_only": "Expert-only", "full_proxy": "Full Proxy",
          "entropy@0.1": "Entropy", "least_confidence@0.1": "Least confidence",
          "probability_gap@0.1": "Probability gap", "renyi2@0.1": "Rényi-2"}
KEYS = ["method", "task", "draw", "seed"]


def save(frame, out, name, index=False):
    path = out / name
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=index)
    tmp.replace(path)


def read_db(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)


def totals(frame, methods):
    by = frame.groupby("method")
    s = by.agg(problems=("task","nunique"), completions=("n","size"), tokens=("n","sum"),
               tokens_mean=("n","mean"), seconds=("seconds","sum"), seconds_mean=("seconds","mean"),
               seconds_median=("seconds","median"), proxy_steps=("on_steps","sum"),
               expert_tokens=("expert_tokens","sum"), anti_tokens=("anti_tokens","sum"),
               catchup_ms=("catchup_ms","sum")).loc[methods]
    s["tokens_s"] = s.tokens / s.seconds
    s["ms_token"] = 1000 / s.tokens_s
    s["proxy_rate"] = s.proxy_steps / s.tokens
    s["expert_forwards"] = np.where(s.index == "expert_only", s.tokens, s.proxy_steps)
    s["anti_forwards"] = s.proxy_steps
    s["aux_forwards"] = s.expert_forwards + s.anti_forwards
    s["aux_tokens"] = s.expert_tokens + s.anti_tokens
    s["vs_base_time_pct"] = 100*(s.seconds/s.at["large_only","seconds"]-1)
    s["vs_base_tokens_s_pct"] = 100*(s.tokens_s/s.at["large_only","tokens_s"]-1)
    s["full_speedup"] = s.at["full_proxy","seconds"]/s.seconds
    s["full_time_saved_pct"] = 100*(1-1/s.full_speedup)
    return s


def identity(old, new, snapshot):
    prev = old[[*KEYS,"n","raw","solution","ids","seconds"]].copy()
    both = new.merge(prev,on=KEYS,suffixes=("","_old"),validate="one_to_one",how="outer",indicator=True)
    if (both["_merge"] != "both").any():
        raise ValueError("Unpaired reference and controlled samples")
    result = both[[*KEYS,"seq","session","position","start","stop","n_old","n","seconds_old","seconds"]].copy()
    result["prompt_match"] = [h == sha256(snapshot[t]["prompt"].encode()).hexdigest()
                              for h,t in zip(both.prompt_sha256,both.task)]
    result["rng_seed_match"] = [rng == stable_seed("humaneval","test",seed,task,draw)
                                for rng,seed,task,draw in zip(both.rng_seed,both.seed,both.task,both.draw)]
    result["token_ids_match"] = [json.loads(a) == json.loads(b) for a,b in zip(both.ids,both.ids_old)]
    result["raw_match"] = both.raw == both.raw_old
    result["solution_match"] = both.solution == both.solution_old
    result["length_delta"] = result.n - result.n_old
    return result


def bootstrap(new, old, spec):
    tasks, methods = spec["tasks"],spec["methods"]
    draws = spec["settings"]["bootstrap_draws"]
    seed = stable_seed("ci", "humaneval-controlled-latency", 42)
    idx = np.random.default_rng(seed).integers(len(tasks),size=(draws,len(tasks)))
    def matrices(frame):
        by = frame.groupby(["task","method"])[["seconds","n"]].sum()
        return [by[field].unstack().loc[tasks,methods].to_numpy() for field in ("seconds","n")]
    task_s, task_n = matrices(new)
    prev_s, _ = matrices(old)
    times, tokens, past = (x[idx].sum(axis=1) for x in (task_s, task_n, prev_s))
    rates = tokens/times
    base, full = methods.index("large_only"),methods.index("full_proxy")
    rows = []
    def add(method, ref, statistic, values, point):
        lo,hi = np.quantile(values,[0.025,0.975])
        rows.append(dict(method=method, reference=ref, statistic=statistic,
                         estimate=point, ci_low=lo, ci_high=hi))
    total, total_rate = task_s.sum(axis=0),task_n.sum(axis=0)/task_s.sum(axis=0)
    for j,method in enumerate(methods):
        add(method,"", "mean_seconds",times[:,j]/150,total[j]/150)
        for k in (base,full):
            ref = methods[k]
            delta = (task_s[:,j]-task_s[:,k])/5
            lo,hi = paired_interval(delta,draws,seed)
            rows.append(dict(method=method,reference=ref,statistic="mean_seconds_difference",
                             estimate=delta.mean(),ci_low=lo,ci_high=hi))
            add(method,ref,"speedup",times[:,k]/times[:,j],total[k]/total[j])
            add(method,ref,"tokens_s_difference",rates[:,j]-rates[:,k],total_rate[j]-total_rate[k])
        prior = prev_s[:,full].sum()/prev_s[:,j].sum()
        add(method,"full_proxy","new_over_old_speedup_ratio",
            (times[:,full]/times[:,j])/(past[:,full]/past[:,j]),(total[full]/total[j])/prior)
    return pd.DataFrame(rows)


def rate_table(frame, field):
    tab = frame.groupby(["method",field],as_index=False).agg(answers=("n","size"),tokens=("n","sum"),
                                                              seconds=("seconds","sum"))
    tab["tokens_s"] = tab.tokens/tab.seconds
    return tab


def telemetry_rows(out, new):
    files = sorted(out.glob("gpu-session-*.csv"))
    gpu = pd.concat([pd.read_csv(p).assign(session=int(p.stem.split("-")[-1])) for p in files],
                    ignore_index=True).sort_values("epoch")
    fields = [k for k in ("gpu_pct","memory_pct","graphics_mhz","sm_mhz","memory_mhz",
                          "temperature_c","power_w","vram_mib") if k in gpu]
    gpu[fields] = gpu[fields].apply(pd.to_numeric,errors="coerce")
    # Assign a poll to an answer only when its timestamp is inside that answer's own session and interval.
    assigned = []
    for sid, chunk in gpu.groupby("session"):
        answers = new[new.session == sid].sort_values("start")
        if answers.empty:
            continue
        hit = pd.merge_asof(chunk, answers[["seq","start","stop"]],left_on="epoch",right_on="start",
                            direction="backward")
        assigned.append(hit[hit.epoch <= hit.stop])
    polls = pd.concat(assigned, ignore_index=True)
    clean = polls.dropna(subset=fields,how="all") if fields else polls.iloc[:0]
    if fields and not clean.empty:
        telemetry_stats = clean[fields].describe(percentiles=[.05,.5,.95]).T
        telemetry_stats.index.name = "field"
        save(telemetry_stats,out,"telemetry-measured-range.csv",True)
    sampled = clean.groupby("seq")[fields].mean()
    linked = new[["seq","method","session","task","draw","n","seconds","prompt_tokens","proxy_rate"]].join(
        sampled,on="seq")
    linked["polls"] = linked.seq.map(clean.groupby("seq").size()).fillna(0).astype(int)
    linked["tokens_s"] = linked.n/linked.seconds
    def corr(a,b):
        return a.corr(b) if len(a)>=3 and a.nunique()>1 and b.nunique()>1 else np.nan
    rows = []
    for label, group in [("all",linked), *list(linked.groupby("method"))]:
        for field in fields:
            pair = group.dropna(subset=[field])
            # Descriptive partial correlation; log lengths account for prefill and short-answer overhead.
            y = np.log(pair.tokens_s)
            design = np.column_stack([np.ones(len(pair)),np.log(pair.n),np.log(pair.prompt_tokens),
                                      pair.proxy_rate,pd.get_dummies(pair.method,drop_first=True,dtype=float)])
            adjusted = np.nan
            if len(pair)>design.shape[1]+2 and pair[field].nunique()>1:
                def residual(values):
                    return values - design @ np.linalg.lstsq(design,values,rcond=None)[0]
                adjusted = corr(residual(pair[field]),residual(y))
            rows.append(dict(method=label,field=field,answers=len(pair),
                             pearson_tokens_s=corr(pair[field],pair.tokens_s),
                             partial_r_log_tokens_s=adjusted))
    return gpu,linked,pd.DataFrame(rows)


def order_effects(new, tasks):
    # Within each method, fit length-adjusted log throughput against position and elapsed time.
    # Resample the 30 whole problems for intervals. Prompt, gate rate and output length can covary.
    result = []
    for method,g in new.groupby("method",sort=False):
        g = g.copy()
        mid = (g.start+g.stop)/2
        time_fraction = (mid-mid.min())/(mid.max()-mid.min())
        x = np.column_stack([np.ones(len(g)),g.position-1,time_fraction,np.log(g.n),
                             np.log(g.prompt_tokens),g.proxy_rate])
        y = np.log(g.n/g.seconds).to_numpy()
        point = np.linalg.lstsq(x,y,rcond=None)[0]
        indexes = np.array([np.flatnonzero(g.task.to_numpy()==t) for t in tasks])
        rng = np.random.default_rng(stable_seed("order-association",42))
        samples = []
        for batch in rng.integers(len(tasks),size=(2000,len(tasks))):
            ix = indexes[batch].ravel()
            samples.append(np.linalg.lstsq(x[ix],y[ix],rcond=None)[0][1:3])
        for j,(field,scale) in enumerate((("position_7_vs_1",6),("end_vs_start",1))):
            lo,hi = np.quantile(np.array(samples)[:,j], [.025,.975])
            result.append(dict(method=method,association=field,percent=100*np.expm1(point[j+1]*scale),
                               ci_low=100*np.expm1(lo*scale),ci_high=100*np.expm1(hi*scale)))
    return pd.DataFrame(result)


def report(out, ref, spec):
    with closing(read_db(out/"samples.sqlite3")) as db:
        new = pd.read_sql_query("SELECT * FROM answers ORDER BY seq",db)
        sessions = pd.read_sql_query("SELECT * FROM sessions ORDER BY id",db)
    with closing(read_db(ref/"samples.sqlite3")) as db:
        original = pd.read_sql_query("SELECT rowid AS original_seq,* FROM samples WHERE phase='test' ORDER BY rowid",db)
    plan = pd.read_csv(out/"execution-plan.csv")
    columns = ["seq","task","draw","method","position","seed","rng_seed"]
    if not plan[columns].equals(new[columns]) or len(new)!=1050 or new.verdict.notna().any():
        raise ValueError(f"Complete all 1,050 ungraded planned generations first ({len(new)} present)")
    if ((new.seconds<=0).any() or (new.n<=0).any() or
            (new.start.to_numpy()[1:] < new.stop.to_numpy()[:-1]).any() or
            any(len(json.loads(ids))!=n for ids,n in zip(new.ids,new.n))):
        raise ValueError("Invalid timing, overlap or generation length")
    methods = spec["methods"]
    old = original[original.task.isin(spec["tasks"])]
    source = pd.read_csv(ref/"test-summary.csv").set_index("method").loc[methods]
    full = totals(original,methods)
    for a,b in (("tokens","tokens"),("seconds","seconds"),("tokens_s","tokens_per_second")):
        np.testing.assert_allclose(full[a],source[b],rtol=1e-10)
    for k in (1,3,5):
        full[f"archived_pass_at_{k}"] = source[f"pass_at_{k}"]
    previous, current = totals(old,methods),totals(new,methods)
    base_order = original[original.method=="large_only"].sort_values("original_seq")
    historical_windows = []
    for label,block in (("first_131_answers",base_order.head(131)),("last_131_answers",base_order.tail(131))):
        paired = original.merge(block[["task","draw","seed"]],on=["task","draw","seed"],validate="many_to_one")
        stats = totals(paired,methods)
        historical_windows.append(stats[["completions","seconds_mean","tokens_s"]].assign(window=label))
    history = pd.concat(historical_windows).reset_index()
    save(history,out,"reference-order-windows.csv")
    save(full,out,"reference-all-131.csv",True)
    save(previous,out,"reference-same-30.csv",True)
    save(current,out,"summary.csv",True)
    comparison = pd.DataFrame(index=current.index)
    for k in ("tokens_s","seconds_mean","tokens_mean","full_speedup"):
        comparison[f"old_{k}"] = previous[k]
        comparison[f"new_{k}"] = current[k]
        comparison[f"change_{k}_pct"] = 100*(current[k]/previous[k]-1)
    save(comparison,out,"comparison-same-30.csv",True)
    snapshot = json.loads((ref/"problems.json").read_bytes())["problems"]
    audit = identity(old,new,snapshot)
    save(audit,out,"answer-comparison.csv")
    match = audit.groupby("method")[["prompt_match","rng_seed_match","token_ids_match","raw_match",
                                     "solution_match"]].mean().loc[methods]
    match["mean_length_delta"] = audit.groupby("method").length_delta.mean()
    match["different_length_answers"] = audit.length_delta.ne(0).groupby(audit.method).sum()
    save(match,out,"agreement.csv",True)
    ci = bootstrap(new,old,spec)
    save(ci,out,"paired-intervals.csv")
    by_position = rate_table(new,"position")
    mid = (new.start+new.stop)/2
    new["time_quarter"] = np.minimum(4, ((mid-mid.min())/(mid.max()-mid.min())*4).astype(int)+1)
    by_time = rate_table(new,"time_quarter")
    save(by_position,out,"position-throughput.csv")
    save(by_time,out,"time-quarter-throughput.csv")
    effects = order_effects(new,spec["tasks"])
    save(effects,out,"order-associations.csv")
    gpu,linked,correlations = telemetry_rows(out,new)
    save(linked,out,"telemetry-by-answer.csv")
    save(correlations,out,"telemetry-correlations.csv")
    measured = float(new.seconds.sum())
    end = float(sessions.stop.max())
    start = float(sessions.start.min())
    session_durations = [(float(s.stop) if pd.notna(s.stop) else new.loc[new.session==s.id,"stop"].max())-s.start
                         for s in sessions.itertuples()]
    runtime = dict(wall_seconds=end-start, active_session_seconds=sum(t for t in session_durations if pd.notna(t)),
                   generation_seconds=measured, first_start_epoch=start,last_stop_epoch=end,sessions=len(sessions),
                   measured=len(new), telemetry_records=len(gpu), answers_with_telemetry=int((linked.polls>0).sum()))
    save_json(out/"runtime.json",runtime)
    from .controlled_latency_figures import figures
    figures(out,methods,current,previous,ci,by_position,gpu,new)
    notes(out,spec,current,previous,full,comparison,ci,audit,match,gpu,correlations,effects,runtime,history)
    print(f'Completed {len(new)} generations, {end-start:.1f} s wall, {measured:.1f} s generation. Report: {out}/report.md',
          flush=True)


def notes(out,spec,cur,prev,full,comparison,ci,audit,match,gpu,correlations,effects,runtime,history):
    methods = spec["methods"]
    selective = methods[3:]
    ent,base = selective[0], "large_only"
    faster = [LABELS[m] for m in selective if cur.at[m,"full_speedup"]>1]
    faster_base = [m for m in selective if cur.at[m,"vs_base_time_pct"]<0]
    def table(headers,rows):
        return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                          *["| "+" | ".join(map(str,row))+" |" for row in rows]])
    def interval(m,ref,stat):
        row = ci[(ci.method==m)&(ci.reference==ref)&(ci.statistic==stat)].iloc[0]
        return f"{row.estimate:.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}]"
    top_speed = cur.loc[selective,"tokens_s"]
    old_speed = prev.loc[selective,"tokens_s"]
    entropy = cur.loc[ent]
    b = cur.loc[base]
    thresholds = spec["frozen"]["primary"]
    windows = history.pivot(index="method",columns="window",values="tokens_s")
    sections = [
        "# HumanEval sampling 추론 속도 통제 실험",
        f"RTX 5070 Ti에서 {len(spec['tasks'])}문제에 방법별로 5개씩 총 {runtime['measured']:,}개 답안을 생성했다. "
        f"실행 세션은 {runtime['sessions']}개였고, 첫 모델 로딩 직전부터 마지막 답안 저장과 telemetry 종료까지 "
        f"{runtime['wall_seconds']:.1f}초, 개별 생성 시간 합계는 {runtime['generation_seconds']:.1f}초였다. "
        "문제 ID와 sample index가 같은 일곱 방법의 실행이 끝날 때마다 다음 sample로 이동했다.",
        "## 비교군별 측정 결과",
        table(["방법","문제","답안","총 토큰","토큰/답안","총 초","평균 초/답안","중앙값 초/답안",
               "tokens/s","ms/token","Proxy 호출률","Full 대비 배속"],
              [[LABELS[m],int(r.problems),int(r.completions),int(r.tokens),f"{r.tokens_mean:.2f}",
                f"{r.seconds:.2f}",f"{r.seconds_mean:.3f}",f"{r.seconds_median:.3f}",f"{r.tokens_s:.2f}",
                f"{r.ms_token:.2f}",f"{r.proxy_rate:.2%}",f"{r.full_speedup:.2f}×"] for m,r in cur.iterrows()]),
        table(["방법","Expert forward","Anti forward","보조 모델 처리 토큰","KV 복원 GPU ms 합계",
               "Base 대비 시간 변화","Base 대비 tokens/s 변화","Full 대비 시간 감소"],
              [[LABELS[m],int(r.expert_forwards),int(r.anti_forwards),int(r.aux_tokens),f"{r.catchup_ms:,.1f}",
                f"{r.vs_base_time_pct:+.2f}%",f"{r.vs_base_tokens_s_pct:+.2f}%",f"{r.full_time_saved_pct:.2f}%"]
               for m,r in cur.iterrows()]),
        "처리량은 총 생성 토큰 수를 총 생성 시간으로 나눴다. KV 복원 비용은 호출을 건너뛴 뒤 보조 모델 두 개가 "
        "캐시를 따라잡는 구간에서 측정한 CUDA event 시간의 합이다. 해당 시간은 생성 시간에 포함된다. "
        "[집계 전체](summary.csv) · [문제 단위 paired bootstrap 95% 구간](paired-intervals.csv)",
        "## 같은 30문제의 기존 실행과 비교",
        table(["방법","기존 tokens/s","신규 tokens/s","변화","기존 초/답안","신규 초/답안","변화",
               "기존 Full 대비 배속","신규 Full 대비 배속 [95% CI]"],
              [[LABELS[m],f"{r.old_tokens_s:.2f}",f"{r.new_tokens_s:.2f}",f"{r.change_tokens_s_pct:+.1f}%",
                f"{r.old_seconds_mean:.3f}",f"{r.new_seconds_mean:.3f}",f"{r.change_seconds_mean_pct:+.1f}%",
                f"{r.old_full_speedup:.2f}",interval(m,"full_proxy","speedup")] for m,r in comparison.iterrows()]),
        "기존 DB의 저장 순서에서 기준선 세 가지는 각 문제와 sample 안에서 번갈아 실행됐고, 네 선택적 방법은 "
        "기준선 이후 방법별로 연속 실행됐다. 위 표는 양쪽 모두 동일한 150개 문제·sample 쌍을 사용한다. "
        "[동일 30문제 비교표](comparison-same-30.csv) · [기존 전체 131문제 집계](reference-all-131.csv)",
        f"기존 Base-only의 첫 131개·마지막 131개 답안 처리량은 각각 {windows.at[base,'first_131_answers']:.2f}, "
        f"{windows.at[base,'last_131_answers']:.2f} tokens/s였다. 같은 문제·sample을 대응시킨 기존 Entropy는 "
        f"{windows.at[ent,'first_131_answers']:.2f}, {windows.at[ent,'last_131_answers']:.2f} tokens/s였다. "
        "[기존 실행 순서 구간별 수치](reference-order-windows.csv)",
        "### 기존 전체 131문제",
        table(["방법","기존 tokens/s","기존 초/답안","기존 pass@1","기존 pass@3","기존 pass@5"],
              [[LABELS[m],f"{r.tokens_s:.2f}",f"{r.seconds_mean:.3f}",f"{r.archived_pass_at_1:.2%}",
                f"{r.archived_pass_at_3:.2%}",f"{r.archived_pass_at_5:.2%}"] for m,r in full.iterrows()]),
        "정확도는 기존 131문제의 채점 결과다. 신규 실험은 채점 없이 추론 시간만 측정했다. "
        "기존 전체와 신규 표본 사이에는 문제 구성 차이도 있다.",
        "## 속도에 대한 해석",
        f"Full Proxy보다 평균 생성 시간이 짧은 선택적 방법은 {len(faster)}개였다"
        +(" ("+", ".join(faster)+")" if faster else "")+". "
        f"동일 30문제에서 기존 선택적 방법의 Full 대비 배속 범위는 "
        f"{prev.loc[selective,'full_speedup'].min():.2f}–{prev.loc[selective,'full_speedup'].max():.2f}×, "
        f"통제 실행에서는 {cur.loc[selective,'full_speedup'].min():.2f}–{cur.loc[selective,'full_speedup'].max():.2f}×였다.",
        f"Entropy와 Base-only의 처리량은 각각 {entropy.tokens_s:.2f}, {b.tokens_s:.2f} tokens/s였다. "
        f"Entropy − Base-only의 처리량 차이는 {interval(ent,base,'tokens_s_difference')} tokens/s, "
        f"평균 시간 차이는 {interval(ent,base,'mean_seconds_difference')}초였다. "
        f"Entropy의 평균 출력 길이는 Base-only의 {entropy.tokens_mean/b.tokens_mean:.3f}배, 처리량은 "
        f"{entropy.tokens_s/b.tokens_s:.3f}배여서 답안당 시간 비율은 "
        f"{entropy.tokens_mean/b.tokens_mean:.3f} / {entropy.tokens_s/b.tokens_s:.3f} = "
        f"{entropy.seconds_mean/b.seconds_mean:.3f}였다. 기존 동일 30문제의 Entropy − Base-only는 "
        f"{prev.at[ent,'tokens_s']-prev.at[base,'tokens_s']:+.2f} tokens/s였다. "
        "이 처리량에는 토큰화, prompt prefill, 종료 검사와 출력 디코딩이 포함된다.",
        "Base-only보다 평균 생성 시간이 짧게 관측된 선택적 방법 수는 "
        +str(len(faster_base))+"개였다. "
        +"아래 표는 방법별 출력 길이와 처리량을 각각 Base-only에 대한 비율로 표시한다.",
        table(["선택적 방법","평균 길이 / Base","처리량 / Base","평균 시간 / Base","신규 / 기존 Full 대비 배속 [95% CI]"],
              [[LABELS[m],f"{cur.at[m,'tokens_mean']/b.tokens_mean:.3f}",f"{cur.at[m,'tokens_s']/b.tokens_s:.3f}",
                f"{cur.at[m,'seconds_mean']/b.seconds_mean:.3f}",interval(m,"full_proxy","new_over_old_speedup_ratio")]
               for m in selective]),
        f"선택적 방법 네 개의 최고·최저 처리량 차이는 기존 동일 문제에서 {old_speed.max()-old_speed.min():.2f}, "
        f"통제 실험에서 {top_speed.max()-top_speed.min():.2f} tokens/s였다. "
        f"기존 전체 131문제에서 같은 차이는 {full.loc[selective,'tokens_s'].max()-full.loc[selective,'tokens_s'].min():.2f} tokens/s였다. "
        "새 배속과 기존 배속의 비가 1이면 크기가 같다. 문제 30개 전체를 복원 추출해 다섯 답안과 모든 방법의 "
        "대응을 유지하고 5,000번 반복했다. 각 반복에서 시간과 토큰 수를 다시 합산했다. 구간은 이번 seed와 선택한 문제에 조건부다.",
        "## 답안 일치와 재현 조건",
        f"기존 sampling 참조 실행은 `{spec['config']['reference']}`이고, 동결값의 출처는 "
        f"`{spec['threshold_origin']}`이다. 해당 greedy 보정값을 기존과 신규 sampling에 그대로 적용했다. "
        "신규 실행은 BF16, CUDA:0, SDPA, alpha 1.0, temperature 0.8, top-p 0.95, 최대 512토큰, test seed 42를 사용했다.",
        table(["방법","동결 threshold","토큰 ID 일치","원문 일치","후처리 답안 일치","길이 변화 토큰/답안"],
              [[LABELS[m],str(thresholds[m.split('@')[0]]['threshold']) if '@' in m else "—",
                f"{match.at[m,'token_ids_match']:.2%}",f"{match.at[m,'raw_match']:.2%}",
                f"{match.at[m,'solution_match']:.2%}",f"{match.at[m,'mean_length_delta']:+.2f}"] for m in methods]),
        f"문제·sample·test seed로 {len(audit):,}쌍을 대응시켰다. 저장된 신규 prompt 해시와 기존 snapshot의 prompt는 "
        f"{audit.prompt_match.sum():,}쌍에서, 신규 draw seed와 기존 키로 복원한 draw seed는 {audit.rng_seed_match.sum():,}쌍에서 "
        f"일치했다. 기존 DB에는 파생 시드나 prompt가 답안별로 중복 저장되지 않았다. 전체 토큰 ID가 일치한 쌍은 "
        f"{audit.token_ids_match.sum():,}개다. [답안별 대조](answer-comparison.csv) · [실행 순서](execution-plan.csv) · [문제 ID](selected-tasks.json)",
        "시간은 두 실행에서 같은 QwenProxy.generate 내부 타이머를 사용했다. 시작 직전과 최종 디코딩 직후 CUDA 동기화, "
        "답안마다 새 KV 캐시와 CUDA sampling generator를 유지했다. 모델을 모두 로드한 뒤 각 방법에 기존과 같은 "
        "4토큰 warm-up을 1회 수행했다. telemetry는 별도 스레드에서 nvidia-smi를 호출했고 측정 루프는 그 응답을 기다리지 않았다. "
        "GPU 표본과 연결하는 시작·종료 시각은 호출 바깥에서 기록하므로 RNG 생성과 반환 처리를 감싼다. "
        "속도 집계는 내부 타이머의 seconds를 사용한다.",
        "## GPU 상태와 실행 순서",
    ]
    details = []
    for field in ("sm_mhz","power_w","temperature_c","gpu_pct","memory_pct","graphics_mhz","memory_mhz","vram_mib"):
        r = correlations[(correlations.method=="all") & (correlations.field==field)]
        if r.empty or field not in gpu or not gpu[field].notna().any():
            details.append([field,"미지원","—","—","—"])
        else:
            row = r.iloc[0]
            def fmt(x):
                return f"{x:+.2f}" if math.isfinite(x) else "산출 불가"
            details.append([field,f"{gpu[field].min():g}–{gpu[field].max():g}",int(row.answers),
                            fmt(row.pearson_tokens_s),fmt(row.partial_r_log_tokens_s)])
    sections += [
        f"1.5초 간격 telemetry {runtime['telemetry_records']:,}건을 기록했다. "
        f"{runtime['answers_with_telemetry']:,}/{len(audit):,}개 답안의 생성 구간에 유효한 표본이 있었다. "
        "시각이 실제 답안 구간 안에 있는 표본만 사용하고 답안 안에서 평균했다. 짧은 답안은 표본이 빠지기 쉬우며, "
        "여러 답안이 같은 문제와 GPU 상태를 공유한다. GPU 상태 전체 범위에는 준비 구간도 포함된다.",
        table(["측정 항목","세션 전체 범위","대응 답안 수","처리량과 Pearson r","보정 후 r"],details),
        "보정 후 r은 방법, log 출력 길이, log prompt 길이, Proxy 호출률을 보정한 GPU 지표와 log 처리량의 잔차 상관이다. "
        "상관계수는 관측된 연관성을 나타내며 클럭이나 전력의 인과 효과를 식별할 수 없다. "
        "P-state 관측값은 "+", ".join(gpu.pstate.dropna().astype(str).unique())+"였다."
        if "pstate" in gpu and gpu.pstate.notna().any() else "WSL에서 P-state를 기록할 수 없었다.",
        table(["방법","7번째 vs 1번째 보정 처리량 변화 [95% CI]","마지막 vs 처음 보정 처리량 변화 [95% CI]"],
              [[LABELS[m], *[f"{r.percent:+.1f}% [{r.ci_low:+.1f}, {r.ci_high:+.1f}]" for r in
                              effects[effects.method==m].itertuples()]] for m in methods]),
        "위의 변화량은 방법별 log 처리량을 실행 위치와 경과 시간에 대해 선형으로 추정하고, 출력 및 prompt 길이의 로그와 "
        "Proxy 호출률을 함께 보정한 값이다. 양 끝점 사이의 추세로 해석한다. 구간은 문제 단위 2,000회 bootstrap으로 "
        "계산했으며 다중비교 보정은 적용하지 않았다. 시간대에는 서로 다른 문제를 실행했으므로 문제 구성의 영향이 남을 수 있다. "
        "[위치별 관측값](position-throughput.csv) · [시간대별 관측값](time-quarter-throughput.csv) · [답안별 telemetry](telemetry-by-answer.csv)",
        "## 그래프",
        " · ".join(f"[{title}](figures/{name}.png)" for title,name in [
            ("평균 시간","seconds_mean"),("처리량","tokens_s"),("평균 토큰 수","tokens_mean"),("Full 대비 배속","full_speedup"),
            ("호출률","proxy_rate"),("같은 30문제 처리량 비교","paired-tokens_s"),("같은 30문제 시간 비교","paired-seconds_mean"),
            ("GPU 클럭과 전력","gpu-clock-power"),("실행 위치별 처리량","position-throughput")]),
    ]
    conclusions = [
        f"기존 동일 30문제에서 Full Proxy보다 짧은 시간을 보인 선택적 방법은 "
        f"{int((prev.loc[selective,'full_speedup']>1).sum())}개, 통제 실행에서는 {len(faster)}개였다. "
        f"Entropy의 Base-only 대비 처리량 변화는 기존 {prev.at[ent,'vs_base_tokens_s_pct']:+.1f}%, "
        f"신규 {entropy.vs_base_tokens_s_pct:+.1f}%였다. 따라서 기존의 Entropy 처리량 우위는 "
        +("이번 표본에서도 관측됐다." if entropy.tokens_s>b.tokens_s else "이번 통제 실행에서 재현되지 않았다."),
    ]
    ratios = ci[(ci.statistic=="new_over_old_speedup_ratio")&ci.method.isin(selective)]
    speedups = ci[(ci.reference=="full_proxy")&(ci.statistic=="speedup")&ci.method.isin(selective)]
    clear = speedups[speedups.ci_low>1]
    uncertain = speedups[(speedups.ci_low<=1)&(speedups.ci_high>=1)]
    if len(clear):
        conclusions.append("Full Proxy 대비 배속의 95% 구간 전체가 1을 넘은 방법은 "
                           +", ".join(LABELS[m] for m in clear.method)+"였다.")
    if len(uncertain):
        conclusions.append("Full Proxy 대비 배속의 95% 구간에 1이 포함된 방법은 "
                           +", ".join(LABELS[m] for m in uncertain.method)+"였다.")
    above_one = ratios[ratios.ci_low>1]
    below_one = ratios[ratios.ci_high<1]
    if len(above_one):
        conclusions.append("동일 문제의 기존 실행보다 Full 대비 배속이 커진 방법 중 배속비 95% 구간 전체가 "
                           "1을 넘은 방법은 "+", ".join(LABELS[m] for m in above_one.method)+"였다.")
    if len(below_one):
        conclusions.append("기존보다 Full 대비 배속이 작아졌고 배속비 95% 구간 전체가 1 아래에 있는 방법은 "
                           +", ".join(LABELS[m] for m in below_one.method)+"였다.")
    if audit.token_ids_match.all():
        conclusions.append("모든 방법에서 대응하는 이전·신규 토큰 ID와 출력 길이가 일치했다. "
                           "같은 방법의 두 실행 간 시간 변화는 생성 길이 변화로 설명할 수 없다. "
                           "서로 다른 방법 사이에서는 출력 길이와 처리량이 모두 달라질 수 있다.")
    else:
        conclusions.append(f"기존과 토큰 ID가 달라진 답안이 {(~audit.token_ids_match).sum()}개 있었다. "
                           "이 답안의 시간 변화에는 생성 경로와 길이 차이가 영향을 줄 수 있다.")
    for field,title in (("position_7_vs_1","실행 위치"),("end_vs_start","시간대")):
        estimates = effects[effects.association==field]
        nonzero = estimates[(estimates.ci_low>0)|(estimates.ci_high<0)]
        conclusions.append(f"{title}에 대한 방법별 보정 추세의 95% 구간이 0을 벗어난 경우는 "
                           f"{len(nonzero)}/7개였다."
                           +(" 해당 방법은 "+", ".join(LABELS[m] for m in nonzero.method)+"였다." if len(nonzero) else ""))
    associations = correlations[(correlations.method=="all") & correlations.field.isin(
        ["sm_mhz","power_w","temperature_c"])].dropna(subset=["partial_r_log_tokens_s"])
    if len(associations):
        names = {"sm_mhz":"SM 클럭","power_w":"전력","temperature_c":"온도"}
        conclusions.append("방법·길이·호출률 보정 후 GPU 지표와 log 처리량의 상관은 "
                           +", ".join(f"{names[r.field]} {r.partial_r_log_tokens_s:+.2f}" for r in associations.itertuples())
                           +"였다. 이전 실험에는 같은 telemetry 시계열이 없어 당시 속도 변동의 원인을 특정하기 어렵다.")
    measured_path = out/"telemetry-measured-range.csv"
    if measured_path.exists():
        ranges = pd.read_csv(measured_path).set_index("field")
        if "sm_mhz" in ranges.index:
            conclusions.append(f"답안 생성 구간에 대응하는 {int(ranges.at['sm_mhz','count']):,}개 표본에서 "
                               f"SM 클럭은 {ranges.at['sm_mhz','min']:,.0f}–{ranges.at['sm_mhz','max']:,.0f} MHz였다. "
                               "[생성 구간 GPU 측정 범위](telemetry-measured-range.csv)")
    sections[-2:-2] = ["## 결론",*conclusions]
    (out/"report.md").write_text("\n\n".join(sections)+"\n")
