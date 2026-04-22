# 错误记录

## Error 1: Slerp 要求严格递增时间戳

**现象：** `ValueError: Times must be in strictly increasing order.`

**原因：** `_sorted_ego_poses` 包含所有 scene 的 ego_pose，其中 5 个时间戳重复（nuScenes mini 数据本身的重复）。

**修复：** 按时间戳去重。

---

## Error 2: Slerp 插值时间超出范围

**现象：** `ValueError: Interpolation times must be within the range [1532402927604844.0, 1542801007452232.0], both inclusive.`

**原因：** 用全局 ego_pose 列表做插值。History 时间窗口向 t0 前推 1.5s，如果 sample 是某 scene 的第一个 keyframe，history 起始时间可能早于全局最早的 ego_pose 时间戳。

**修复：** 按 scene 构建独立的 ego_pose 列表，不再使用全局列表。每个 scene 只收集该 scene 内 sample_data 引用的 ego_pose。同时在 `_interpolate_egoposes` 中用 `np.clip` 将查询时间戳 clamp 到 scene 的 ego_pose 范围内（scene 首尾 sample 的 history/future 窗口会超出可用数据范围）。
