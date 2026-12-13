"""Static figures for the controlled HumanEval timing report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .controlled_latency_report import LABELS


def figures(out, methods, current, previous, ci, by_position, gpu, new):
    directory = out / "figures"
    directory.mkdir(exist_ok=True)
    labels = [LABELS[m] for m in methods]
    y = np.arange(len(methods))
    colors = ["#32678a"]*3 + ["#237d72"]*4

    def finish(fig, name):
        fig.savefig(directory / (name+".png"),dpi=160)
        plt.close(fig)

    for field, title, unit, scale, stat in (
        ("seconds_mean","Mean generation time","Seconds per answer",1,"mean_seconds"),
        ("tokens_s","Generation throughput","Generated tokens per second",1,None),
        ("tokens_mean","Mean output length","Generated tokens per answer",1,None),
        ("full_speedup","Speedup relative to Full Proxy","Full Proxy time / method time",1,"speedup"),
        ("proxy_rate","Proxy call rate","Generated positions with guidance (%)",100,None),
    ):
        fig, ax = plt.subplots(figsize=(8.2,4.5),layout="constrained")
        values = current[field].to_numpy()*scale
        ax.barh(y,values,color=colors,height=.6)
        high = values.copy()
        if stat:
            intervals = ci[ci.statistic == stat]
            if stat == "speedup":
                intervals = intervals[intervals.reference=="full_proxy"]
            ordered = intervals.set_index("method").loc[methods]
            high = ordered.ci_high.to_numpy()
            ax.hlines(y,ordered.ci_low,high,color="#182e38",lw=1.3)
            ax.plot(ordered.ci_low,y,"|",color="#182e38",ms=7)
            ax.plot(high,y,"|",color="#182e38",ms=7)
        for i,(point,upper) in enumerate(zip(values,high)):
            ax.annotate(f"{point:.2f}",(max(point,upper),i),xytext=(5,0),textcoords="offset points",
                        va="center",fontsize=9)
        if field=="full_speedup":
            ax.axvline(1,color="#535c63",linestyle=":",lw=1)
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        if stat:
            unit += "\nWhiskers show 95% problem-bootstrap intervals"
        ax.set(xlim=(0,max(high)*1.18),xlabel=unit,title=title+" · HumanEval, 30 problems")
        finish(fig,field)

    for field,title,unit in (("seconds_mean","Mean generation time","Seconds per answer"),
                             ("tokens_s","Generation throughput","Generated tokens per second")):
        fig,ax = plt.subplots(figsize=(8.3,5.5),layout="constrained")
        ax.barh(y-.17,previous[field],height=.31,color="#a2aab3",label="Original run")
        ax.barh(y+.17,current[field],height=.31,color="#237d72",label="Interleaved run")
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.set(xlabel=unit,title=title+" · same 30 HumanEval problems in both runs")
        fig.legend(loc="outside lower center",ncols=2,frameon=False)
        finish(fig,"paired-"+field)

    fig,axes = plt.subplots(2,1,figsize=(9,5.2),sharex=True,layout="constrained")
    origin = min(new.start.min(),gpu.epoch.min()) if len(gpu) else new.start.min()
    for ax,field,label in zip(axes,["sm_mhz","power_w"],["SM clock (MHz)","GPU power (W)"]):
        if field in gpu and gpu[field].notna().any():
            for _,rows in gpu.groupby("session"):
                ax.plot((rows.epoch-origin)/60,rows[field],color="#32678a" if field=="sm_mhz" else "#237d72",
                        lw=.9)
        else:
            ax.text(.5,.5,"Unavailable in this session",ha="center",transform=ax.transAxes)
        ax.set_ylabel(label)
    axes[0].set_title("GPU telemetry during the controlled run")
    axes[-1].set_xlabel("Elapsed minutes")
    finish(fig,"gpu-clock-power")

    fig,axes = plt.subplots(2,4,figsize=(11,5.4),sharex=True,sharey=True,layout="constrained")
    for ax,method,color in zip(axes.flat,methods,colors):
        part=by_position[by_position.method==method]
        ax.plot(part.position,part.tokens_s,"o-",color=color,lw=1.5,ms=4)
        ax.axhline(current.at[method,"tokens_s"],color="#909ba3",ls=":",lw=1)
        ax.set_title(LABELS[method],fontsize=10)
        ax.set_xticks(range(1,8))
        ax.grid(axis="y",alpha=.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.05,.5,"Dotted line: overall\nmethod throughput",transform=axes.flat[-1].transAxes)
    fig.supxlabel("Method position within the same problem and draw")
    fig.supylabel("Generated tokens per second")
    fig.suptitle("Throughput by execution position · same 30 HumanEval problems")
    finish(fig,"position-throughput")
