# 独立遮挡块草稿

旧版草稿只有一个整帧马赛克预览，剪映只能把整段预览当成一个片段处理。现在草稿包会额外生成 `media/editable_overlays/`。

目录中的每个 MOV 对应一个持续跟踪的目标，例如 `face-0.mov`。每个文件有以下特性

- 实心源画面补丁，原位置的非目标像素来自原视频，目标区域替换为马赛克或白条
- 与原视频同样的帧数、帧率和时间起点
- 每个目标都是独立片段，可以单独删除
- 选中片段后可以直接鼠标拖拽，也可以移动、缩放、旋转、调整透明度、删除和撤销
- `editable_overlays.json` 记录目标编号、目标类型、有效帧范围、补丁原点和尺寸

## 剪映操作

1. 解压草稿 ZIP。
2. 在剪映素材区导入 `media/original.mp4`，再多选导入 `media/editable_overlays/` 下的 MOV。
3. 把原视频放到最底层，把每个 `face-*.mov` 或 `eyes-*.mov` 放到上方轨道，所有片段左边缘对齐到 0 秒。
4. 在时间线中点击某一个独立 MOV。右侧基础面板中的位置、缩放和旋转只作用于当前片段。
5. 删除误检时只选中对应片段并按 Delete。其余遮挡块不会被删除。
6. 想临时恢复某个目标时，可以点击时间线左侧的眼睛图标关闭该轨道。

如果使用剪映的“替换片段”把补丁换入已有整帧片段，剪映会继承原片段的画面变换，选中框可能暂时覆盖整个画布。这是替换操作的变换继承行为。补丁文件仍保持自己的源尺寸，选中后把右侧缩放恢复到需要的大小，再拖动画布即可完成单块校正。更稳妥的流程是直接把每个 `face-*.mov` 放到原视频上方的新轨道，避免继承旧片段的变换。

补丁使用实心 H.264 MOV，因此剪映画布能命中整个片段矩形，直接拖拽比透明视频更稳定。每个目标仍是独立轨道，删除或撤销只影响当前目标。补丁初始位置与原视频像素对齐，移动后会连同补丁内的源画面一起移动，适合人工校正位置和尺寸。需要完全程序化地改变某一帧时，继续修改 `tracks.jsonl` 并重新渲染。

![独立遮挡块导入时间线](assets/jianying/jianying_overlay_timeline_drag.png)

![只显示独立遮挡块](assets/jianying/jianying_overlay_only_before_move.png)

![调整遮挡块缩放](assets/jianying/jianying_overlay_scale_slider.png)

![只选中一个遮挡块](assets/jianying/jianying_overlay_selected_only.png)

![删除独立遮挡块后其余轨道仍保留](assets/jianying/jianying_overlay_delete_single.png)

![撤销后恢复独立遮挡块](assets/jianying/jianying_overlay_delete_single_undo.png)

## 格式说明

独立素材使用 H.264 编码的 MOV 和 `yuv420p`，不依赖透明通道，因此 Windows 剪辑软件不会把透明区误当成黑底，也能稳定命中素材。若要保留完全原始的像素级轨迹，继续使用 `tracks.jsonl` 和 `render_from_draft.py`，`mosaic_preview.mp4` 仍可直接做成片，`privacy_mask.mp4` 可配合亮度键使用。

每个独立素材仍然是渲染后的像素块，检测坐标和跟踪结果保存在 `tracks.jsonl`。需要改变跟踪路径时，直接修改 `tracks.jsonl` 后运行

```powershell
python render_from_draft.py --draft draft.json --output corrected.mp4
```

这样可以同时保留剪映里的手工调整和程序化的逐帧修正。

仓库的 `releases/FaceMosaicStudio-editable-overlays-sample.zip` 是一份轻量 120 帧样例草稿包，`releases/FaceMosaicStudio-editable-overlays-600f.zip` 是完整 600 帧多人样例。两个包都可以直接解压导入剪映，校验值在同目录的 `.sha256` 文件中。完整回归指标见 `docs/editable-overlays-patches-validation.json`。
