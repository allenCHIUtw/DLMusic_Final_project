"""將 runs/demo_v3/showcase.html 與其參照的 WAV 音檔轉為 MP3 並內嵌成單一可攜式 HTML 檔。

用法：
    python src/pack_demo_v3.py            # 輸出 runs/demo_v3/Hum-to-Inpaint_demo.html
"""
import base64
import io
import json
import re
from pathlib import Path

import soundfile as sf

DEMO = Path(__file__).resolve().parents[1] / "runs" / "demo_v3"

page = (DEMO / "showcase.html").read_text(encoding="utf-8")
songs = json.loads(re.search(r"const SONGS=(\[.*?\]);", page).group(1))
keys = ["original", "cut", "hum_clean", "hum_typical", "hum_heavy", "hum_real_audio",
        "fill_clean", "fill_typical", "fill_heavy", "fill_real", "fill_nohum"]

audio = {}
for s in songs:
    for k in keys:
        name = f"{s['id']}_{k}.wav"
        y, sr = sf.read(DEMO / name, dtype="float32")
        buf = io.BytesIO()
        sf.write(buf, y, sr, format="MP3")
        audio[name] = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def swap(old, new):
    global page
    assert page.count(old) == 1, old
    page = page.replace(old, new)


swap("const SONGS=", f"const AUDIO={json.dumps(audio)};\nconst SONGS=")
swap('$("orig").src=s.id+"_original.wav";$("cut").src=s.id+"_cut.wav";',
     '$("orig").src=AUDIO[s.id+"_original.wav"];$("cut").src=AUDIO[s.id+"_cut.wav"];')
swap('$("hum").src=st.hum?s.id+"_"+st.hum+".wav":"";',
     'st.hum?$("hum").src=AUDIO[s.id+"_"+st.hum+".wav"]:$("hum").removeAttribute("src");')
swap('$("fill").src=s.id+"_fill_"+st.k+".wav";', '$("fill").src=AUDIO[s.id+"_fill_"+st.k+".wav"];')
# 給外部觀眾：數字用白話說明，並附資料來源與授權
swap("<b>−0.34 nats</b><span>給和弦後，遮罩區每格的負對數似然下降（H1）</span>",
     "<b>和弦有幫助</b><span>多給和弦時，模型對被切掉那段的預測明顯更準</span>")
swap("</div>\n</main>",
     '</div>\n<p class="sub" style="margin-top:28px;font-size:12px">資料來源：POP909 (Wang et al., ISMIR 2020)；'
     "HumTrans (Liu et al., 2023)，授權 CC BY-NC 4.0，真人哼唱片段經裁切與轉檔。本頁僅供學術展示，非商業用途。</p>\n</main>")

out = DEMO / "Hum-to-Inpaint_demo.html"
out.write_text(page, encoding="utf-8")
print(f"{out}  {out.stat().st_size / 1e6:.1f} MB，{len(audio)} 段音檔")
