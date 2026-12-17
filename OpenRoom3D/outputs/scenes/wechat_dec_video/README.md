# 微信视频场景成果

![左：参考帧；中：200 步渲染；右：30,000 步渲染](comparison_200_30000.png)

用同一个留出视角比较，PSNR 从 18.32 dB 升至 29.53 dB。COLMAP 主模型注册了 197／200 帧。

- [分割与移动对比](editable/object_edit_check.jpg)展示前景笔记本的原场景、孤立渲染和移动后场景。
- [多物体结果](editable/multi/)包含完整场景、五个互不重叠的物体 NPZ、分割掩码和可视化。掩码文件名按 COLMAP 注册帧文件名排序后的序号编号，从 0 开始。掩码由 SAM 2 推断。
- [桌面平面](editable/table_plane.npz)用于把拖动轴对齐桌面。移开物体后，原遮挡区域可能出现重建伪影。

在项目的 `OpenRoom3D` 代码目录、用已配置的项目查看器环境启动：

```bash
base=outputs/scenes/wechat_dec_video/editable
python scripts/object_pose_viewer.py \
  --scene "$base/multi/scene.npz" --plane "$base/table_plane.npz" \
  --object "前景蓝屏笔记本=$base/multi/obj_laptop.npz" \
  --object "棕色水杯=$base/multi/obj_cup.npz" \
  --object "中间黑色笔记本=$base/multi/obj_black.npz" \
  --object "左侧白色笔记本=$base/multi/obj_silver.npz" \
  --object "后排灰色笔记本=$base/multi/obj_rear.npz" \
  --port 7017
```