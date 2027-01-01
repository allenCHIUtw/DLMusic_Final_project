# 共用 MIDI I/O

實作：`hum2edit/adapters/midi.py`，實作 `ports.MidiIO`。
此模組不包含 POP909 載入、tokenization、A/B/C 裁切或生成模型。

安裝可選依賴（既有 backend 環境若已有 mido，無需重裝）：

```bash
python -m pip install -e '.[midi]'
```

使用：

```python
from pathlib import Path
from hum2edit.adapters.midi import MidoMidiIO

midi = MidoMidiIO()
document = midi.read(Path("input.mid"))
print(document.notes, document.bar_edges)
print(document.source_data.track_names)
print(document.source_data.beat_to_seconds(4))
midi.write(document, Path("output.mid"))
```

內部拍點為 quarter-note beats，與 tempo 無關；6/8 一小節長 3 個此單位。
PPQ 與 tempo map 保留在 immutable `MidiSource`；小節尾依最後事件（含 EOT 靜音）覆蓋。
沒有拍號／tempo 時預設 4/4、120 BPM；空檔仍有一小節。
相同 tick 的衝突 tempo／拍號、無法唯一配對的同音重疊等資料會拋出 `PipelineError`。

`dataclasses.replace(document, notes=...)` 可寫回新的音符視圖；未變動的音符與所有非音符事件保留。
單獨 replace(notes=...) 不是局部編輯完整性保證。局部編輯請走已實作的 `LocalMidiMerger`／`LocalIntegrityValidator`：
與 B 相交的音可截短／移除／接續，直接 CC64 尾音可變；無關音符事件、release velocity、非音符事件及其順序仍需相同。
符號發聲涵蓋 note-on/off、CC64（>=64）及 CC121（Reset All Controllers）。CC121 在該 channel 關閉延音踏板並釋放踏板維持的尾音；仍按住的音符繼續等待 note-off。原始 CC121 事件保留，不宣稱合成器包絡／音訊等價；其餘未支援的 sostenuto／channel-mode 控制器仍明確拒絕。
原始資料來源不明的 `source_data` 會被拒絕，避免不知情地丟掉事件。

和弦契約與 PR 差異、驗證與限制請見 [pr_differences.md](pr_differences.md)。

POP909 資料 factory 額外指定 `MidoMidiIO(note_overlap="fifo", global_conflicts="last")`，
以處理實際同音重疊與全域事件衝突，解析假設保存在 `MidiSource.diagnostics`；預設仍嚴格拒絕。
新建的 score 文件會依 `track_roles` 寫出軌名（含無音符的角色軌），不自動載入和弦。
資料層的 score 座標與原始 MIDI 座標分離，詳見 [pop909_data.md](pop909_data.md)。
