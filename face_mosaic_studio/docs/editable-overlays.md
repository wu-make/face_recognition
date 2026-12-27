# 独立遮挡块草稿

旧版草稿只有一个整帧马赛克预览，剪映只能把整段预览当成一个片段处理。现在草稿包会额外生成 `media/editable_overlays/`。

目录中的每个 MOV 对应一个持续跟踪的目标，例如 `face-0.mov`。每个文件有以下特性

- 透明背景，只有对应目标的马赛克或白条有像素
- 与原视频同样的帧数、帧率和时间起点
- 每个目标都是独立片段，可以单独删除
- 选中片段后可以移动、缩放、旋转、调整透明度
- `editable_overlays.json` 记录目标编号、目标类型和有效帧范围

## 剪映操作

1. 解压草稿 ZIP。
2. 在剪映素材区导入 `media/original.mp4`，再多选导入 `media/editable_overlays/` 下的 MOV。
3. 把原视频放到最底层，把每个 `face-*.mov` 或 `eyes-*.mov` 放到上方轨道，所有片段左边缘对齐到 0 秒。
4. 在时间线中点击某一个独立 MOV。右侧基础面板中的位置、缩放和旋转只作用于当前片段。
5. 删除误检时只选中对应片段并按 Delete。其余遮挡块不会被删除。
6. 想临时恢复某个目标时，可以点击时间线左侧的眼睛图标关闭该轨道。

当前版本剪映对透明视频片段的画布鼠标命中区域存在兼容性差异。右侧位置、缩放、旋转控件对独立片段稳定有效，删除和 Ctrl+Z 也已实测。若画布直接拖拽没有响应，先点击时间线中的目标片段，再用右侧位置控件调整，效果不会影响其他轨道。

![独立遮挡块导入时间线](assets/jianying/jianying_overlay_timeline_drag.png)

![只显示独立遮挡块](assets/jianying/jianying_overlay_only_before_move.png)

![调整遮挡块缩放](assets/jianying/jianying_overlay_scale_slider.png)

![只选中一个遮挡块](assets/jianying/jianying_overlay_selected_only.png)

![删除独立遮挡块后其余轨道仍保留](assets/jianying/jianying_overlay_delete_single.png)

![撤销后恢复独立遮挡块](assets/jianying/jianying_overlay_delete_single_undo.png)

## 格式说明

独立素材使用 PNG 编码的 MOV 和 `rgba` 透明通道。剪映在 Windows 上能保留透明区并显示对应的马赛克块，适合单独选中后移动、缩放或删除。若某个剪辑软件不支持透明通道，可以继续使用 `mosaic_preview.mp4` 做成片，或使用 `privacy_mask.mp4` 配合软件的亮度键。

每个独立素材仍然是渲染后的像素块，检测坐标和跟踪结果保存在 `tracks.jsonl`。需要改变跟踪路径时，直接修改 `tracks.jsonl` 后运行

```powershell
python render_from_draft.py --draft draft.json --output corrected.mp4
```

这样可以同时保留剪映里的手工调整和程序化的逐帧修正。

仓库的 `releases/FaceMosaicStudio-editable-overlays-sample.zip` 是一份带 29 个独立遮挡块的完整 600 帧样例草稿包，可以直接解压导入剪映。
