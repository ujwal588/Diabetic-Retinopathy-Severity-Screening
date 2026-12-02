"""Medical-themed local dashboard for the Diabetic Retinopathy research model."""
import base64,hashlib,io,json,time
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import streamlit as st
import pandas as pd
from PIL import Image,UnidentifiedImageError
CLASSES=("No DR","Mild","Moderate","Severe","Proliferative DR")

CHECKPOINT=ROOT/"artifacts"/"checkpoints"/"best_model.pt"
REPORTS=ROOT/"reports"
st.set_page_config(page_title="RetinaScreen | DR Severity Screening",page_icon="◉",layout="wide")
st.markdown("""
<style>
.stApp{background:radial-gradient(ellipse at 10% 0%,rgba(204,251,241,.45) 0,transparent 42%),radial-gradient(ellipse at 92% 15%,rgba(224,242,254,.55) 0,transparent 40%),linear-gradient(180deg,#f8fafc 0%,#f1f5f9 100%);color:#0f172a}
.stApp [data-testid="stAppViewContainer"]{position:relative;z-index:1}
header[data-testid="stHeader"]{background:transparent!important;box-shadow:none!important}
header[data-testid="stHeader"] [data-testid="stToolbar"]{background:transparent!important}
.block-container{max-width:1180px;padding-top:1.5rem;padding-bottom:3rem}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{display:none!important}
[data-testid="stMetric"]{background:#ffffff;border:1px solid #e2e8f0;padding:1rem 1.1rem;border-radius:14px;box-shadow:0 4px 14px rgba(15,23,42,.04)}
[data-testid="stMetricLabel"] p{color:#475569!important;font-size:.82rem;font-weight:600}[data-testid="stMetricValue"]{color:#0f172a;font-weight:750}
.stTabs [data-baseweb="tab-list"]{gap:.45rem;border-bottom:1px solid #cbd5e1;padding:.1rem .15rem}
.stTabs [data-baseweb="tab"]{color:#475569!important;font-weight:600;padding:.55rem 1rem}
.stTabs [aria-selected="true"]{color:#0f766e!important;border-bottom:3px solid #0f766e!important;background:#f0fdfa!important;border-radius:9px 9px 0 0;font-weight:700}
.stButton>button{background:#0f766e;color:#ffffff;border:1px solid #0f766e;border-radius:10px;font-weight:650;min-height:2.8rem;transition:background .15s,transform .15s,box-shadow .15s}
.stButton>button:hover{background:#115e59;border-color:#115e59;color:#ffffff;box-shadow:0 6px 16px rgba(15,118,110,.22);transform:translateY(-1px)}
[data-testid="stFileUploader"] section{border:1.5px dashed #94a3b8;background:#ffffff;border-radius:14px;transition:border-color .15s}
[data-testid="stFileUploader"] section:hover{border-color:#0f766e}
.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#ffffff 55%,#f0fdfa 100%);border:1px solid #cbd5e1;border-left:6px solid #0f766e;border-radius:18px;padding:1.45rem 1.8rem;margin:.25rem 0 .85rem;box-shadow:0 8px 24px rgba(15,23,42,.05)}
.hero:after{content:"";position:absolute;width:180px;height:180px;border:22px solid rgba(204,251,241,.55);border-radius:50%;right:36px;top:-74px;pointer-events:none}
.hero .eyebrow{color:#0f766e;text-transform:uppercase;letter-spacing:.12em;font-weight:750;font-size:.74rem}
.hero h1{color:#0f172a;margin:.3rem 0 .35rem;font-size:1.95rem;letter-spacing:-.02em}.hero p{color:#334155;margin:0;max-width:780px;font-size:.98rem;line-height:1.5}
.note{background:#fffbeb;border:1px solid #fde68a;border-left:4px solid #d97706;padding:.75rem 1.05rem;border-radius:10px;color:#78350f;margin:.5rem 0 1.15rem;font-size:.92rem;box-shadow:0 2px 8px rgba(15,23,42,.03)}
.card{background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:1.2rem 1.25rem;box-shadow:0 4px 16px rgba(15,23,42,.04);color:#1e293b}.muted{color:#475569;font-size:.88rem}
.why-card{background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:1.05rem 1.15rem;margin:.85rem 0;color:#334155;line-height:1.6;box-shadow:0 4px 14px rgba(15,23,42,.04)}
.guidance-card{background:#f8fafc;border:1px solid #cbd5e1;border-left:4px solid #0f766e;border-radius:12px;padding:.95rem 1.05rem;margin:.7rem 0;color:#334155;line-height:1.6;font-size:.92rem}
.grade{color:#0f172a;font-size:1.65rem;font-weight:750;margin:.15rem 0 .35rem}
.pill{display:inline-block;padding:.3rem .75rem;border-radius:99px;font-weight:700;font-size:.84rem;background:#dcfce7;color:#166534;border:1px solid #bbf7d0}
.pill-ref{background:#fef3c7;color:#92400e;border:1px solid #fde68a}
.eyebrow{color:#0f766e;text-transform:uppercase;letter-spacing:.11em;font-weight:750;font-size:.73rem}
.upload-card{background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:1.2rem 1.3rem;box-shadow:0 4px 14px rgba(15,23,42,.04);color:#1e293b}
[data-testid="stVerticalBlockBorderWrapper"]{background:#ffffff;border-color:#e2e8f0!important;border-radius:16px;box-shadow:0 4px 16px rgba(15,23,42,.04)}
.step-dot{display:inline-block;background:#ccfbf1;color:#0f766e;border-radius:50%;width:1.65rem;height:1.65rem;text-align:center;line-height:1.65rem;font-weight:750;margin-right:.45rem}
.small-note{color:#475569;font-size:.86rem;line-height:1.55}

/* Quiet visual hierarchy: soft surfaces, consistent spacing, and clearer controls. */
.stApp{font-family:Inter,"Segoe UI",sans-serif}
h1,h2,h3,h4{letter-spacing:-.025em;color:#102a35}
h2{font-size:1.55rem!important;margin:1.35rem 0 .75rem!important}
h3{font-size:1.22rem!important}
.block-container{max-width:1160px;padding-top:1.35rem;padding-bottom:3.5rem}
.stTabs [data-baseweb="tab-list"]{background:rgba(255,255,255,.78);border:1px solid #dbe7e8;border-radius:14px;padding:.35rem;gap:.25rem;box-shadow:0 5px 18px rgba(15,45,55,.045)}
.stTabs [data-baseweb="tab"]{border-radius:10px;padding:.62rem 1.05rem;transition:background .16s ease,color .16s ease}
.stTabs [aria-selected="true"]{background:#e8f5f3!important;border-bottom:0!important;color:#0f766e!important}
[data-testid="stMetric"]{background:linear-gradient(145deg,#fff 0%,#f7fbfb 100%);border-color:#dce8e8;box-shadow:0 7px 20px rgba(15,45,55,.055);transition:transform .16s ease,box-shadow .16s ease}
[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:0 10px 24px rgba(15,45,55,.085)}
[data-testid="stMetricLabel"] p{font-size:.84rem!important;line-height:1.25}
[data-testid="stMetricValue"]{font-size:1.8rem!important;letter-spacing:-.035em}
.hero{display:flex;align-items:center;justify-content:space-between;gap:1.5rem;background:linear-gradient(115deg,#fff 0%,#f5fbfa 72%,#e8f5f3 100%);border:1px solid #d8e6e5;border-left:6px solid #0f766e;padding:1.55rem 1.8rem;margin:.15rem 0 .7rem;box-shadow:0 12px 30px rgba(15,45,55,.065)}
.hero:after{width:166px;height:166px;border:20px solid rgba(15,118,110,.08);right:34px;top:-70px}
.hero:before{content:"◉";position:absolute;right:5.45rem;top:2.35rem;color:#0f766e;font-size:2.3rem;opacity:.32;pointer-events:none}
.hero .eyebrow{font-size:.72rem;letter-spacing:.14em}
.hero h1{font-size:2.05rem;line-height:1.12;margin:.45rem 0 .45rem;max-width:760px}
.hero p{font-size:1rem;line-height:1.58;max-width:720px}
.note{border-radius:12px;box-shadow:0 4px 12px rgba(120,53,15,.045)}
.card,.why-card,.upload-card,[data-testid="stVerticalBlockBorderWrapper"]{border-color:#dce8e8;box-shadow:0 7px 20px rgba(15,45,55,.05)}
[data-testid="stFileUploader"] section{background:linear-gradient(145deg,#fff,#f7fbfb);padding:1.15rem;border-color:#a8c7c4}
[data-testid="stFileUploader"] section small{color:#475569}
[data-testid="stDataFrame"]{border:1px solid #dce8e8;border-radius:12px;overflow:hidden;box-shadow:0 4px 15px rgba(15,45,55,.04)}
[data-testid="stImage"] img{border-radius:12px}
[data-testid="stStatusWidget"]{border-radius:12px}
.grade-tile{height:100%;min-height:84px;padding:.8rem .85rem;background:linear-gradient(145deg,#fff,#f4f9f8);border:1px solid #dce8e8;border-radius:13px;box-shadow:0 4px 14px rgba(15,45,55,.035)}
.grade-tile span{display:block;color:#0f766e;font-size:.67rem;font-weight:750;letter-spacing:.12em;margin-bottom:.32rem}
.grade-tile b{display:block;color:#243d48;font-size:.95rem;line-height:1.25}
.stCaption{color:#64748b}
hr{border-color:#dce8e8!important;margin:1.2rem 0!important}
@media(max-width:760px){
 .block-container{padding:1rem .85rem 2.5rem}
 .hero{padding:1.2rem 1.15rem;border-radius:15px}
 .hero h1{font-size:1.6rem}
 .hero:before{right:2.7rem;top:2rem;font-size:1.8rem}
 .hero:after{right:-55px}
 .stTabs [data-baseweb="tab-list"]{overflow-x:auto;flex-wrap:nowrap}
 .stTabs [data-baseweb="tab"]{padding:.55rem .7rem;font-size:.88rem;white-space:nowrap}
 [data-testid="stMetricValue"]{font-size:1.45rem!important}
}

</style>
""",unsafe_allow_html=True)

def load_json(path):
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError,json.JSONDecodeError,OSError):return None
def pct(x):return "—" if x is None else f"{100*x:.1f}%"
GRADE_GUIDE=(
    "No abnormalities visible on the clinical grading scale.",
    "Mild NPDR: microaneurysms only.",
    "Moderate NPDR: more findings than mild, below severe criteria.",
    "Severe NPDR criteria (4-2-1 rule), without proliferative changes.",
    "New abnormal vessels or bleeding inside or in front of the retina.",
)
def follow_up_note(grade):
    if grade>=4:
        return "This is the model's highest category and the demo flags it as referable. If this is a real image, use the result as a reason to arrange prompt eye-care review, not as a diagnosis. This unvalidated model cannot set urgency."
    if grade>=2:
        return "This demo places the image in its referable group. If this is a real image from someone with diabetes, arrange review by an eye-care professional. This model cannot diagnose, determine urgency, or choose a follow-up interval."
    return "This demo places the image in its non-referable group, which does not rule out diabetic retinopathy. People with diabetes should keep their clinician-recommended dilated eye exams; the National Eye Institute advises a comprehensive dilated exam at least yearly."
def draw_probability_axes(ax,probabilities,scale=1.0,show_title=True):
    indices=list(range(len(CLASSES)));labels=[f"{i} · {name}" for i,name in enumerate(CLASSES)]
    grade=max(indices,key=lambda i:probabilities[i])
    short_labels=[f"{i}\n{name}" for i,name in enumerate(CLASSES)]
    bars=ax.bar(indices,probabilities,color=["#a6d834" if i==grade else "#d8ddcb" for i in indices],width=.62)
    ax.set_xticks(indices,short_labels);ax.set_ylim(0,1.15);ax.set_yticks([0,.25,.5,.75,1.0],["0%","25%","50%","75%","100%"])
    if show_title:ax.set_title("Five-class model scores",loc="left",fontsize=13*scale,fontweight="bold",color="#30342c",pad=10*scale)
    ax.set_ylabel("Temperature-scaled score",fontsize=10*scale,color="#55594f");ax.tick_params(axis="x",labelsize=9*scale,colors="#30342c",pad=5);ax.tick_params(axis="y",labelsize=9*scale,colors="#666a60")
    ax.grid(axis="y",color="#e8ebdf",linewidth=.8);ax.set_axisbelow(True);ax.spines[["top","right"]].set_visible(False)
    for bar,value in zip(bars,probabilities):ax.text(bar.get_x()+bar.get_width()/2,min(value+.025,1.08),f"{value:.1%}",va="bottom",ha="center",fontsize=9*scale,color="#45493f")
def probability_plot(probabilities):
    """Render the same fixed-scale vertical probability chart for UI and PDF."""
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.2,4.0),dpi=130);draw_probability_axes(ax,probabilities)
    fig.tight_layout();buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=160,bbox_inches="tight");plt.close(fig)
    return buffer.getvalue()
def probability_svg(probabilities):
    """Render a compact static SVG so screening does not initialize Matplotlib."""
    width,height=720,350; left,right,top,bottom=54,18,20,82
    plot_w=width-left-right; plot_h=height-top-bottom
    grade=max(range(len(probabilities)),key=lambda i:probabilities[i])
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Fixed scale five grade model scores">', '<rect width="100%" height="100%" rx="12" fill="#ffffff"/>']
    for tick in (0,.25,.5,.75,1):
        y=top+plot_h*(1-tick)
        parts.append(f'<path d="M{left} {y:.1f}H{width-right}" stroke="#e7edda"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="12" fill="#687166">{tick:.0%}</text>')
    labels=("No DR","Mild","Moderate","Severe","Proliferative DR")
    group=plot_w/5; bar_w=group*.55
    for i,(label,value) in enumerate(zip(labels,probabilities)):
        x=left+group*i+(group-bar_w)/2; bar_h=plot_h*max(0,min(float(value),1)); y=top+plot_h-bar_h
        color="#91c62b" if i==grade else "#dce5cb"
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{color}"/>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{max(top+13,y-7):.1f}" text-anchor="middle" font-size="12" fill="#45493f">{float(value):.1%}</text>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{height-49}" text-anchor="middle" font-size="12" fill="#30342c">{i}</text>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{height-27}" text-anchor="middle" font-size="11" fill="#30342c">{label}</text>')
    parts.append('</svg>')
    return ''.join(parts)

def report_heading(fig,y,symbol,title,x=.085):
    from matplotlib.patches import Circle
    fig.add_artist(Circle((x+.012,y-.007),.012,transform=fig.transFigure,facecolor="#f1f8db",edgecolor="#b7d956",linewidth=.8,zorder=2))
    fig.text(x+.012,y-.007,symbol,fontsize=8.5,weight="bold",color="#617a25",ha="center",va="center",zorder=3)
    fig.text(x+.035,y,title,fontsize=12.5,weight="bold",color="#30342c",va="top")
def training_plot(history):
    """Render fixed-scale training curves as a non-interactive PNG."""
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    frame=pd.DataFrame(history).set_index("epoch")
    fig,axes=plt.subplots(2,1,figsize=(8.4,5.3),dpi=120)
    for ax,(train_key,val_key,title) in zip(axes,(("train_loss","validation_loss","Loss per epoch"),("train_accuracy","validation_accuracy","Accuracy per epoch"))):
        if train_key in frame:ax.plot(frame.index,frame[train_key],color="#a6d834",linewidth=2.5,label="Training")
        if val_key in frame:ax.plot(frame.index,frame[val_key],color="#85897e",linewidth=2.2,label="Validation")
        ax.set_title(title,loc="left",fontsize=11,fontweight="semibold",color="#30342c")
        ax.set_xlim(1,max(int(frame.index.max()),2));ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if "accuracy" in title.lower():ax.set_ylim(0,1)
        ax.set_xlabel("Epoch");ax.grid(axis="y",color="#e8ebdf",linewidth=.8);ax.spines[["top","right"]].set_visible(False);ax.legend(frameon=False,loc="best")
    fig.tight_layout();buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=150,bbox_inches="tight");plt.close(fig)
    return buffer.getvalue()
def screening_report(result):
    """Create a clean, one-page educational PDF report in memory."""
    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle,Ellipse,FancyBboxPatch
    fig=plt.figure(figsize=(8.27,11.69),facecolor="#fbfcf8")
    ink="#30382f";muted="#687166";lime="#a6d834"
    def panel(x,y,w,h,color,edge="#e8eddf"):
        fig.add_artist(FancyBboxPatch((x,y),w,h,transform=fig.transFigure,boxstyle="round,pad=.008,rounding_size=.018",facecolor=color,edgecolor=edge,linewidth=.8,zorder=-1))
    # Brand and title
    fig.add_artist(plt.Line2D([.075,.075],[.934,.978],color=lime,linewidth=5,solid_capstyle="round"))
    fig.add_artist(Ellipse((.098,.958),.028,.015,transform=fig.transFigure,facecolor="none",edgecolor="#829f32",linewidth=1.4))
    fig.add_artist(Circle((.098,.958),.004,transform=fig.transFigure,facecolor=lime,edgecolor="none"))
    fig.text(.122,.974,"RETINASCREEN  ·  UNIVERSITY RESEARCH DEMO",fontsize=9,color="#718d2b",weight="bold",va="top")
    fig.text(.122,.946,"Retinal image screening report",fontsize=19,color=ink,weight="bold",va="top")
    # Verdict receives the strongest visual emphasis.
    panel(.075,.805,.85,.105,"#eff7da",edge="#dcebb9")
    fig.text(.105,.887,"MODEL VERDICT",fontsize=8.5,color="#718d2b",weight="bold",va="top")
    fig.text(.105,.858,f"Grade {result['grade']}  ·  {result['class_name']}",fontsize=17,color=ink,weight="bold",va="top")
    flag="REFERABLE" if result["referable"] else "NON-REFERABLE"
    flag_color="#8b5c16" if result["referable"] else "#56731f"
    fig.text(.895,.855,flag,fontsize=9,color=flag_color,weight="bold",ha="right",va="top",bbox=dict(boxstyle="round,pad=.55",fc="#fff8df" if result["referable"] else "#f7faed",ec="none"))
    fig.text(.105,.823,"A model output for learning; it is not a diagnosis or a measure of urgency.",fontsize=9.5,color=muted,va="top")
    # Compact context and severity scale
    fig.text(.085,.782,"ABOUT THIS SCREEN",fontsize=8.5,color="#718d2b",weight="bold",va="top")
    intro="Diabetes can damage retinal blood vessels. Early changes may have no symptoms; screening photos do not replace an eye exam."
    fig.text(.085,.757,textwrap.fill(intro,95),fontsize=9.5,color=ink,va="top",linespacing=1.25)
    panel(.075,.642,.85,.074,"#f0f5fb",edge="#e2eaf2")
    fig.text(.095,.699,"FIVE-GRADE SCALE",fontsize=8,color="#627c93",weight="bold",va="top")
    names=["No DR","Mild","Moderate","Severe","Proliferative"]
    for i,name in enumerate(names):
        x=.105+i*.163
        fig.add_artist(Circle((x,.666),.010,transform=fig.transFigure,facecolor="#fff",edgecolor="#b7cbd8",linewidth=.8))
        fig.text(x,.666,str(i),fontsize=7.5,color="#587286",weight="bold",ha="center",va="center")
        fig.text(x+.017,.666,name,fontsize=8.2,color=ink,va="center")
    fig.text(.095,.648,"Dataset severity labels; not confirmed findings for this image.",fontsize=8.2,color=muted,va="center")
    # Fixed-scale chart in its own lightly tinted section.
    panel(.075,.363,.85,.252,"#ffffff",edge="#e6ebdf")
    fig.text(.095,.595,"MODEL SCORES",fontsize=8.5,color="#718d2b",weight="bold",va="top")
    fig.text(.095,.572,f"Temperature-scaled scores (T={result.get('calibration_temperature',1.0):.3f})",fontsize=9,color=muted,va="top")
    probability_ax=fig.add_axes([.13,.386,.75,.164]);draw_probability_axes(probability_ax,result["probabilities"],scale=.9,show_title=False)
    probability_ax.set_ylabel("");probability_ax.tick_params(axis="x",labelsize=8,pad=3);probability_ax.tick_params(axis="y",labelsize=8,pad=2)
    # Separate image explanation and human follow-up panels.
    panel(.075,.075,.52,.263,"#f0f7e4",edge="#e3edcf")
    panel(.635,.075,.29,.263,"#fff7e8",edge="#f0e6cf")
    fig.text(.098,.316,"IMAGE EXPLANATION",fontsize=8.5,color="#718d2b",weight="bold",va="top")
    fig.text(.098,.292,"Two complementary model-sensitivity views; neither identifies lesions.",fontsize=7.8,color=muted,va="top")
    gradcam=result["gradcam"]; occlusion=result["occlusion"]
    source_bytes=result.get("source_image_bytes")
    source=Image.open(io.BytesIO(source_bytes)).convert("RGB") if source_bytes else gradcam
    items=[("UPLOAD",source),("GRAD-CAM",gradcam),("OCCLUSION",occlusion)]
    box_w,box_h=.115,.145
    for idx,(label,display) in enumerate(items):
        x=.105+idx*.158
        fig.text(x+box_w/2,.268,label,fontsize=6.8,color=muted,weight="bold",ha="center",va="top")
        aspect=display.width/display.height
        image_w=min(box_w,box_h*aspect);image_h=image_w/aspect
        ax=fig.add_axes([x+(box_w-image_w)/2,.105+(box_h-image_h)/2,image_w,image_h])
        ax.imshow(display);ax.axis("off")
    fig.text(.658,.316,"WHAT TO DO WITH THIS",fontsize=8.1,color="#92713a",weight="bold",va="top")
    guidance=follow_up_note(int(result["grade"]))
    fig.text(.658,.287,textwrap.fill(guidance,33),fontsize=8.9,color=ink,va="top",linespacing=1.3)
    urgent="Sudden vision changes or new floaters need prompt professional attention, regardless of this result."
    fig.text(.658,.14,textwrap.fill(urgent,33),fontsize=8.0,color="#775d35",weight="bold",va="top",linespacing=1.2)
    # One quiet footer keeps the educational boundary visible without competing.
    fig.text(.085,.048,"Research prototype · not clinically validated · cannot diagnose or set urgency. Keep clinician-recommended dilated eye exams.",fontsize=8.1,color=muted,va="top")
    fig.text(.085,.030,"Educational references: National Eye Institute · American Academy of Ophthalmology DR Preferred Practice Pattern (2025)",fontsize=7.7,color="#858b80",va="top")
    buffer=io.BytesIO()
    with PdfPages(buffer) as pdf:pdf.savefig(fig,facecolor=fig.get_facecolor())
    plt.close(fig);return buffer.getvalue()
@st.cache_resource(show_spinner="Loading EfficientNet-B0…")
def cached_model(path,modified):
    import torch
    from src.pipeline import load_model
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model,ck=load_model(path,device);return model,ck,device

metrics=load_json(REPORTS/"letterbox_full_test_metrics.json")
bootstrap=load_json(REPORTS/"test_bootstrap_ci.json")
calibration=load_json(REPORTS/"calibration_metrics.json")
history=load_json(REPORTS/"training_history.json")
preprocessing_comparison=load_json(REPORTS/"letterbox_full_comparison.json")
ready=CHECKPOINT.is_file()

dataset_label=(metrics or {}).get("dataset","APTOS 2019")
st.markdown(f"""<div class="hero"><div><div class="eyebrow">RetinaScreen &nbsp;·&nbsp; {dataset_label} &nbsp;·&nbsp; RESEARCH DEMO</div><h1>Diabetic Retinopathy Severity Screening</h1><p>Explore five-grade retinal image results, model performance, and visual explanations in one place.</p></div></div><div class="note"><b>Research prototype · Not for clinical diagnosis.</b> Class scores use post-hoc temperature scaling; this does not make them clinical certainty.</div>""",unsafe_allow_html=True)
overview_tab, screen_tab, performance_tab, about_tab = st.tabs(["Overview", "Screen an image", "Performance", "About"], on_change="rerun", key="section_tabs")

if overview_tab.open:
    with overview_tab:
        st.subheader("Active model performance · letterbox preprocessing")
        if metrics:
            cols=st.columns(5)
            for col,(label,key) in zip(cols,[("Test accuracy","accuracy"),("Macro-F1","macro_f1"),("Quadratic weighted kappa","quadratic_weighted_kappa"),("Referable sensitivity","referable_sensitivity"),("Referable specificity","referable_specificity")]):
                col.metric(label,pct(metrics.get(key)))
                ci=(bootstrap or {}).get("metrics",{}).get(key)
                if ci:col.caption(f"95% CI {pct(ci['lower_95'])}–{pct(ci['upper_95'])}")
            st.caption(f"Deduplicated {metrics.get('dataset', 'APTOS 2019')} {metrics.get('split', 'held-out test partition')} · n={metrics.get('n',0)}. Intervals are stratified bootstrap estimates, not external validation.")
        else:st.info("Run python demo.py --accuracy to populate held-out metrics.")
        if preprocessing_comparison:
            st.markdown("#### Preprocessing comparison")
            st.caption("Both EfficientNet-B0 models were fully trained on the same real APTOS split and training setup. Letterbox preserves image proportions and keeps the full image in frame; it is the active screening model.")
            comparison_rows=[]
            for split_name, split_key in (("Validation (n=530)","validation"),("Test (n=531)","test")):
                split_data=preprocessing_comparison.get(split_key,{})
                for model_key, model_name in (("baseline","Stretch resize"),("letterbox","Letterbox · active")):
                    score=split_data.get(model_key,{})
                    comparison_rows.append({"Split":split_name,"Preprocessing":model_name,"Accuracy":score.get("accuracy"),"Macro-F1":score.get("macro_f1"),"QWK":score.get("quadratic_weighted_kappa")})
            comparison_frame=pd.DataFrame(comparison_rows)
            st.dataframe(comparison_frame.style.format({"Accuracy":"{:.1%}","Macro-F1":"{:.3f}","QWK":"{:.3f}"}),width="stretch",hide_index=True)
            st.caption("The test partition had appeared in earlier project reports, so this comparison is descriptive rather than a new independent benchmark.")
        left,right=st.columns([1.1,.9],gap="large")
        with left:
            st.markdown("#### Training history")
            if history:
                chart=base64.b64encode(training_plot(history)).decode("ascii")
                st.html(f'<img src="data:image/png;base64,{chart}" alt="Fixed-scale training and validation loss and accuracy curves" style="display:block;width:100%;height:auto;pointer-events:none;user-select:none;border-radius:8px;">')
                st.caption("Fixed-scale static charts · checkpoint selected by validation loss.")
            else:st.info("Training curves appear after a training run.")
        with right:
            st.markdown("#### Referable DR rule")
            st.markdown('<div class="card"><b>Non-referable</b> · predicted grade 0–1<br><br><b>Referable</b> · predicted grade 2–4<br><br><span class="muted">Derived from the five-grade argmax.</span></div>',unsafe_allow_html=True)
            st.markdown("#### Five severity grades")
            grade_columns=st.columns(5,gap="small")
            for i,(column,name) in enumerate(zip(grade_columns,CLASSES)):
                with column:st.markdown(f'<div class="grade-tile"><span>GRADE {i}</span><b>{name}</b></div>',unsafe_allow_html=True)

if screen_tab.open:
    with screen_tab:
        st.markdown('<div class="eyebrow">A closer look · one image at a time</div>',unsafe_allow_html=True)
        st.subheader("Try the model on a retinal image")
        st.markdown('<p class="small-note">Choose a clear, centered fundus photo. Your image stays in this local session and is not saved by the app.</p>',unsafe_allow_html=True)
        if not ready:st.error("The trained checkpoint is missing. Train the model before screening.")
        else:
            upload=st.file_uploader("Choose a retinal image",type=["jpg","jpeg","png"],key="fundus",help="JPEG or PNG; 224 × 224 minimum, 24 megapixels maximum.")
            image=None
            if upload:
                raw=upload.getvalue()
                try:
                    with Image.open(io.BytesIO(raw)) as probe:probe.verify()
                    with Image.open(io.BytesIO(raw)) as decoded:image=decoded.convert("RGB")
                    if min(image.size)<224:st.error("Image dimensions must be at least 224 × 224.")
                    elif image.width*image.height>24_000_000:st.error("Image exceeds the 24-megapixel limit.")
                except (UnidentifiedImageError,OSError,ValueError):st.error("Could not decode this image. Choose a valid JPEG or PNG.")
            result=st.session_state.get("screen_result")
            if upload and image and min(image.size)>=224 and image.width*image.height<=24_000_000:
                preview,details=st.columns([.95,1.05],gap="large",vertical_alignment="top")
                with preview:
                    with st.container(border=True):
                        st.markdown('<div class="eyebrow">Your image</div>',unsafe_allow_html=True)
                        st.image(image,width=300,caption=f"{image.width} × {image.height} · {upload.name}")
                        if st.button("Run screening and create map",type="primary",width="stretch"):
                            with st.status("Preparing the image analysis…",expanded=True) as progress:
                                try:
                                    progress.write("Loading the trained EfficientNet-B0 checkpoint.")
                                    net,ck,device=cached_model(str(CHECKPOINT.resolve()),CHECKPOINT.stat().st_mtime_ns)
                                    progress.write("Calculating the five class scores, Grad-CAM, and occlusion check.")
                                    start=time.perf_counter()
                                    from src.pipeline import predict_image
                                    with st.spinner("The model is analyzing your image…"):out=predict_image(image,net,ck["config"],device)
                                    screen_result={**out,"elapsed":time.perf_counter()-start,"filename":upload.name,"input_digest":hashlib.sha256(raw).hexdigest(),"source_image_bytes":raw}
                                    report_key=(screen_result["input_digest"],screen_result["grade"],tuple(screen_result["probabilities"]))
                                    st.session_state["screen_result"]=screen_result
                                    st.session_state["screen_report_key"]=report_key
                                    st.session_state.pop("screen_report_pdf",None)
                                    st.session_state.pop("screen_report_error",None)
                                    progress.write("Preparing the downloadable report.")
                                    try:
                                        report_pdf=screening_report(screen_result)
                                        st.session_state["screen_report_pdf"]=report_pdf
                                        progress.update(label="Analysis complete · prediction, map, and report are ready",state="complete",expanded=False)
                                    except Exception as report_exc:
                                        st.session_state["screen_report_error"]=str(report_exc)
                                        progress.update(label="Analysis complete · report could not be prepared",state="complete",expanded=False)
                                except Exception as exc:
                                    progress.update(label="Analysis could not be completed",state="error",expanded=True)
                                    st.error(f"Inference failed: {exc}")
                with details:
                    with st.container(border=True):
                        st.markdown('<div class="eyebrow">What happens next</div>',unsafe_allow_html=True)
                        st.markdown('<br><span class="step-dot">1</span><b>Classify</b><p class="small-note">The model estimates probabilities across five DR severity grades.</p><span class="step-dot">2</span><b>Summarize</b><p class="small-note">A simple grade 2–4 rule marks the prediction as referable for this demo.</p><span class="step-dot">3</span><b>Visualize</b><p class="small-note">Grad-CAM highlights image regions with greater influence on its selected class.</p><hr><span class="small-note">A sensitivity view is a model explanation, not evidence of a lesion. Scores are temperature-scaled with a dedicated calibration holdout; this does not make them clinical certainty.</span>',unsafe_allow_html=True)
            elif not upload:
                st.markdown('<div class="upload-card"><div class="eyebrow">A simple three-step study</div><br><span class="step-dot">1</span>Choose a JPEG or PNG&nbsp;&nbsp; <span class="step-dot">2</span>Run the local model&nbsp;&nbsp; <span class="step-dot">3</span>Explore the prediction and map<br><br><span class="small-note">For best results, use a centered, well-lit fundus image at least 224 pixels on each side.</span></div>',unsafe_allow_html=True)
            result=st.session_state.get("screen_result")
            if upload and result and result.get("input_digest")==hashlib.sha256(upload.getvalue()).hexdigest():
                st.divider();title,download=st.columns([.72,.28],vertical_alignment="center")
                with title:st.markdown('<div class="eyebrow">Your model readout</div><h3>Prediction and visual explanation</h3>',unsafe_allow_html=True)
                with download:
                    report_key=(result.get("input_digest"),result["grade"],tuple(result["probabilities"]))
                    if st.session_state.get("screen_report_key")!=report_key:
                        st.session_state["screen_report_key"]=report_key
                        st.session_state.pop("screen_report_pdf",None)
                    if "screen_report_pdf" in st.session_state:
                        st.download_button("Download report (PDF)",data=st.session_state["screen_report_pdf"],file_name="retinascreen_screening_report.pdf",mime="application/pdf",width="stretch")
                    elif st.session_state.get("screen_report_error"):
                        st.warning("The prediction is ready, but the PDF could not be created: "+st.session_state["screen_report_error"])
                left,right=st.columns([.9,1.1],gap="large")
                with left:
                    flag="Referable · grade 2–4" if result["referable"] else "Non-referable · grade 0–1"
                    pill_cls="pill pill-ref" if result["referable"] else "pill"
                    st.markdown(f'<div class="card"><div class="muted">Predicted severity</div><div class="grade">Grade {result["grade"]} · {result["class_name"]}</div><p><span class="{pill_cls}">{flag}</span></p><span class="muted">Processed in {result["elapsed"]:.2f} s · calibration-set temperature scaling (T={result["calibration_temperature"]:.3f})</span></div>',unsafe_allow_html=True)
                    ranked=sorted(enumerate(result["probabilities"]),key=lambda pair:pair[1],reverse=True)
                    first,second=ranked[:2]
                    st.markdown(f'<div class="why-card"><div class="eyebrow">Why this grade?</div><br>The classifier selected <b>{CLASSES[first[0]]}</b> because it had the highest model score ({pct(first[1])}). The next closest class was <b>{CLASSES[second[0]]}</b> ({pct(second[1])}). The referral badge follows the project rule: grades 2–4 are marked referable.<br><br><span class="muted">Scores are scaled using one temperature fit on a separate calibration partition; they are not clinical certainty. Grad-CAM and occlusion show model sensitivity, not confirmed lesions.</span></div>',unsafe_allow_html=True)
                    st.markdown("#### Class probabilities")
                    st.html(probability_svg(result["probabilities"]))
                    st.markdown(f'<div class="guidance-card"><b>Professional follow-up context</b><br>{follow_up_note(int(result["grade"]))}</div>',unsafe_allow_html=True)
                with right:
                    st.markdown("#### What influenced this output?")
                    st.caption("Two post-hoc sensitivity views · neither is a lesion detector")
                    map_left,map_right=st.columns(2,gap="small")
                    with map_left:
                        st.image(result["gradcam"],caption="Grad-CAM · gradient influence on the selected class.",width="stretch")
                    with map_right:
                        st.image(result["occlusion"],caption="Occlusion · areas where neutral masking lowered the selected score.",width="stretch")
                    st.caption("The methods provide different views of model sensitivity; neither proves a highlighted area is a lesion or explains clinical reasoning.")

if performance_tab.open:
    with performance_tab:
        st.subheader("Held-out performance")
        if metrics:
            st.write(f"Metrics use the deduplicated {metrics.get('split', 'held-out test partition')} (**n={metrics['n']}**).")
            left,right=st.columns(2,gap="large")
            with left:
                st.markdown("#### Per-grade results");rows=[]
                for i,n in enumerate(CLASSES):
                    r=metrics.get("per_class",{}).get(n,{})
                    rows.append({"Grade":i,"Support":int(r.get("support",0)),"Precision":r.get("precision",0),"Recall":r.get("recall",0),"F1":r.get("f1-score",0)})
                table=pd.DataFrame(rows,index=list(CLASSES))
                st.dataframe(table.style.format({"Precision":"{:.3f}","Recall":"{:.3f}","F1":"{:.3f}"}),width="stretch")
                st.markdown("#### Recall and F1");st.bar_chart(table[["Recall","F1"]],color=["#85a93e","#315b4e"],height=280)
            with right:
                st.markdown("#### Confusion matrix");cm=REPORTS/"letterbox_full_test_confusion_matrix.png"
                if cm.is_file():st.image(str(cm),caption="Rows are true grades; columns are predictions.",width="stretch")
                st.markdown("#### Binary screening");a,b=st.columns(2);a.metric("Sensitivity",pct(metrics.get("referable_sensitivity")));b.metric("Specificity",pct(metrics.get("referable_specificity")))
                st.caption("Referable means grades 2–4, derived from five-class predictions.")
            if bootstrap:
                st.markdown("#### Test-set uncertainty · stratified bootstrap");items=[]
                labels={"accuracy":"Accuracy","macro_f1":"Macro-F1","quadratic_weighted_kappa":"QWK","referable_sensitivity":"Sensitivity","referable_specificity":"Specificity"}
                for key,label in labels.items():
                    q=bootstrap["metrics"][key];items.append({"Metric":label,"Estimate":q["estimate"],"Lower 95%":q["lower_95"],"Upper 95%":q["upper_95"]})
                st.dataframe(pd.DataFrame(items).set_index("Metric").style.format("{:.3f}"),width="stretch")
        else:st.info("Run python demo.py --accuracy after training to generate metrics.")
        if calibration:
            st.divider();st.markdown("#### Confidence calibration")
            before=calibration["test"]["uncalibrated"];after=calibration["test"]["temperature_scaled"]
            st.caption(f"One temperature (T={calibration['temperature']:.3f}) was fitted by minimizing negative log-likelihood on the dedicated calibration holdout, separate from model selection. Temperature scaling changes confidence scores, not the predicted grade.")
            c1,c2,c3=st.columns(3)
            c1.metric("Test NLL",f"{before['negative_log_likelihood']:.3f}",delta=f"{after['negative_log_likelihood']-before['negative_log_likelihood']:+.3f} after scaling",delta_color="inverse")
            c2.metric("Test Brier score",f"{before['multiclass_brier_score']:.3f}",delta=f"{after['multiclass_brier_score']-before['multiclass_brier_score']:+.3f} after scaling",delta_color="inverse")
            c3.metric("Test ECE · 10 bins",f"{before['expected_calibration_error_10_bins']:.3f}",delta=f"{after['expected_calibration_error_10_bins']-before['expected_calibration_error_10_bins']:+.3f} after scaling",delta_color="inverse")
            reliability=REPORTS/"calibration_reliability.png"
            if reliability.is_file():st.image(str(reliability),caption="Descriptive reliability diagram on the fixed APTOS test split.",width=420)
            st.caption("The calibration holdout is separate from this checkpoint's training updates and validation-based selection, but it was in the superseded model's training pool. The test partition also appeared in earlier reports, so these results are retrospective.")
        comparison=REPORTS/"model_comparison.csv"
        st.divider();st.markdown("#### Model comparison")
        if comparison.is_file():
            comparison_table=pd.read_csv(comparison)
            sample_count=int(comparison_table["Test images"].iloc[0])
            st.caption(f"Same held-out test images for every row · n={sample_count}. These feature-head models reuse features from the active letterbox EfficientNet-B0; they are not independent image architectures.")
            display_columns=["Model","Accuracy","Macro-F1","Quadratic weighted kappa","Referable sensitivity","Referable specificity"]
            st.dataframe(comparison_table[display_columns].style.format({"Accuracy":"{:.1%}","Macro-F1":"{:.1%}","Quadratic weighted kappa":"{:.3f}","Referable sensitivity":"{:.1%}","Referable specificity":"{:.1%}"}),width="stretch",hide_index=True)
            st.caption("Higher values indicate better results on this split. These research results are not clinical validation.")
            with st.expander("What are the model differences?"):
                st.markdown("""- **EfficientNet-B0:** the original image model learns visual patterns and makes the grade directly.
- **Logistic regression:** a simple linear rule on the same image features.
- **RBF support vector machine:** a more flexible nonlinear rule on those features.
- **Random forest:** combines many decision trees to make a prediction.

The three alternatives reuse EfficientNet features. Their settings were selected on validation and refit on train+validation features; the test set was not used for selection. The fixed test set has appeared in earlier reports, so these refreshed scores are descriptive.""")
        else:
            st.info("Run `python scripts/compare_classifiers.py` to train the alternatives and create the comparison table.")
        ablation=REPORTS/"loss_weighting_ablation.csv"
        if ablation.is_file() and (metrics or {}).get("dataset")=="IDRiD":
            st.divider();st.markdown("#### Class-weighting ablation · validation only")
            st.caption("Same 80-image validation split; official test set was not used.")
            plot=REPORTS/"loss_weighting_ablation.png"
            if plot.is_file():st.image(str(plot),width="stretch")
            st.dataframe(pd.read_csv(ablation),width="stretch",hide_index=True)

if about_tab.open:
    with about_tab:
        st.markdown('<div class="eyebrow">Model &amp; Methodology</div>',unsafe_allow_html=True)
        st.subheader("Transparent Five-Grade DR Baseline")
        st.write("RetinaScreen evaluates an EfficientNet-B0 classifier trained on five diabetic retinopathy severity grades, pairing held-out test metrics and bootstrap confidence intervals with per-image Grad-CAM and occlusion sensitivity maps.")
        left,right=st.columns(2,gap="large")
        with left:
            with st.container(border=True):
                st.markdown("#### Model at a glance")
                status="Trained checkpoint available" if ready else "Checkpoint missing · train before screening"
                st.markdown(f"**Status** · {status}  \n**Architecture** · ImageNet EfficientNet-B0 with five outputs.  \n**Input** · 224 × 224 letterboxed RGB, ImageNet normalization.  \n**Training** · AdamW, inverse-square-root class weighting, seed 42, early stopping on validation loss.  \n**Explanation** · Grad-CAM at the final feature block, plus a 32 × 32 occlusion sensitivity check.")
        with right:
            with st.container(border=True):
                st.markdown("#### Data and care")
                st.markdown("**Dataset** · APTOS 2019 Blindness Detection (3,662 labeled fundus images; 3,534 unique after exact-duplicate removal, split 70/15/15).  \n**Source** · Aravind Eye Hospital / Kaggle APTOS 2019.  \n**Privacy** · Uploaded image bytes are used for local inference and are not saved by this UI.  \n**Limit** · Single APTOS dataset for current model selection; IDRiD test data were used in earlier project comparisons, so no independent external validation is claimed. Scores use post-hoc validation temperature scaling.")
        st.warning("Academic demonstration only. Validation-fitted temperature scaling does not establish clinical reliability. Class imbalance and single-dataset limits remain; do not use for care.")
        st.markdown("#### References")
        st.markdown("- [APTOS 2019 Blindness Detection on Kaggle](https://www.kaggle.com/c/aptos2019-blindness-detection)  \n- [EfficientNet: Rethinking Model Scaling (Tan & Le, 2019)](https://arxiv.org/abs/1905.11946)  \n- [Grad-CAM: Visual Explanations from Deep Networks (Selvaraju et al., 2017)](https://arxiv.org/abs/1610.02391)")
