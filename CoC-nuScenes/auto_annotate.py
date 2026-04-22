"""Auto-annotate nuScenes scenes with CoC events using vLLM + Qwen3 VL.

Implements the paper's CoC pipeline:
1. Detect decision moments via meta-action transitions on ego trajectory
2. Extract 2s history + 6s future trajectory per decision
3. Output structured CoC (longitudinal/lateral decision + critical components + trace)
"""

import json
import os
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from qwen_vl_utils import process_vision_info
from scipy.spatial.transform import Rotation
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ─── 配置 ───────────────────────────────────────────────────────
NUSCENES_DIR = Path(__file__).resolve().parent.parent / "nuScenes-mini" / "v1.0-mini"
OUTPUT_FILE = Path(__file__).resolve().parent / "coc_events.json"
VIDEO_DIR = Path(__file__).resolve().parent / "videos"

MODEL_ID = "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"

HISTORY_SECONDS = 2.0       # 2s history window
FUTURE_SECONDS = 6.0        # 6s future trajectory
MAX_NEW_TOKENS = 2048

# Meta-action 检测阈值
SPEED_STOPPED = 0.5         # m/s
ACCEL_THRESHOLD = 1.0       # m/s²
BRAKE_THRESHOLD = -1.0      # m/s²
YAW_THRESHOLD = 5.0         # deg/s

# ─── 模型加载 ────────────────────────────────────────────────────
processor = None
llm = None


def load_model():
    global processor, llm
    print(f"Loading model {MODEL_ID} ...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    llm = LLM(
        model=MODEL_ID,
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
        max_model_len=10240,
        enforce_eager=False,
        tensor_parallel_size=int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").count(",") + 1),
        seed=0,
    )
    print("Model loaded")


# ─── nuScenes 数据加载 ───────────────────────────────────────────
def load_nuscenes_meta():
    meta = {}
    for name in ("scene", "sample", "sample_data", "ego_pose"):
        with open(NUSCENES_DIR / f"v1.0-mini/{name}.json") as f:
            meta[name] = json.load(f)
    meta["sd_by_token"] = {sd["token"]: sd for sd in meta["sample_data"]}
    meta["ep_by_token"] = {ep["token"]: ep for ep in meta["ego_pose"]}
    return meta


def get_scene_keyframes(meta, scene_name):
    scene = next(s for s in meta["scene"] if s["name"] == scene_name)
    samples = []
    token = scene["first_sample_token"]
    while token:
        s = next(x for x in meta["sample"] if x["token"] == token)
        samples.append(s)
        token = s["next"]
    return samples


def _find_cam_sd(meta, sample_token, camera="CAM_FRONT"):
    for sd in meta["sample_data"]:
        if sd.get("sample_token") == sample_token and sd["is_key_frame"]:
            if camera in sd.get("filename", ""):
                return sd
    return None


def _get_ego_pose(meta, sample_token):
    sd = _find_cam_sd(meta, sample_token)
    if sd:
        return meta["ep_by_token"].get(sd["ego_pose_token"])
    return None


# ─── Ego 状态计算 ────────────────────────────────────────────────
def compute_ego_states(meta, samples):
    """计算每帧的 speed、acceleration、yaw_rate。"""
    states = []
    prev_pos = None
    prev_rot = None
    prev_ts = None
    prev_speed = 0.0

    for s in samples:
        ego = _get_ego_pose(meta, s["token"])
        if ego is None:
            states.append({"speed": 0.0, "accel": 0.0, "yaw_rate": 0.0})
            continue

        pos = np.array(ego["translation"][:2])
        rot = Rotation.from_quat(ego["rotation"][1:] + [ego["rotation"][0]])
        ts = s["timestamp"]
        dt = (ts - prev_ts) / 1e6 if prev_ts is not None else 0.0

        if prev_pos is not None and dt > 0:
            speed = float(np.linalg.norm(pos - prev_pos) / dt)
            accel = (speed - prev_speed) / dt
            rel_rot = prev_rot.inv() * rot
            yaw_change = rel_rot.as_euler("zyx", degrees=True)[0]
            yaw_rate = yaw_change / dt
        else:
            speed, accel, yaw_rate = 0.0, 0.0, 0.0

        states.append({
            "speed": round(speed, 2),
            "accel": round(accel, 2),
            "yaw_rate": round(yaw_rate, 2),
        })
        prev_pos, prev_rot, prev_ts, prev_speed = pos, rot, ts, speed

    return states


# ─── Meta-Action 检测 ────────────────────────────────────────────
def classify_driving_state(state):
    """粗粒度驾驶状态分类。"""
    speed = state["speed"]
    accel = state["accel"]
    yaw_rate = state["yaw_rate"]

    if speed < SPEED_STOPPED:
        longitudinal = "stopped"
    elif accel > ACCEL_THRESHOLD:
        longitudinal = "accelerating"
    elif accel < BRAKE_THRESHOLD:
        longitudinal = "decelerating"
    else:
        longitudinal = "cruising"

    if abs(yaw_rate) < YAW_THRESHOLD:
        lateral = "straight"
    else:
        lateral = "turning"

    return longitudinal, lateral


def detect_decision_moments(states):
    """检测有意义的驾驶状态转换帧。"""
    transitions = []
    prev_lon, prev_lat = None, None

    for i, state in enumerate(states):
        lon, lat = classify_driving_state(state)
        if prev_lon is not None and i >= 2:
            lon_changed = lon != prev_lon
            lat_changed = lat != prev_lat
            if lon_changed or lat_changed:
                parts = []
                if lon_changed:
                    parts.append(f"{prev_lon}→{lon}")
                if lat_changed:
                    parts.append(f"{prev_lat}→{lat}")
                transitions.append((i, ", ".join(parts)))
        prev_lon, prev_lat = lon, lat

    return transitions


# ─── History & Future 提取 ───────────────────────────────────────
def extract_history(meta, samples, keyframe_idx):
    """提取 keyframe 前 2s 的帧索引（约 4 帧 @2Hz）。"""
    kf_ts = samples[keyframe_idx]["timestamp"]
    history_start = kf_ts - HISTORY_SECONDS * 1e6
    history = []
    for i in range(keyframe_idx + 1):
        if samples[i]["timestamp"] >= history_start:
            history.append(i)
    if len(history) < 3 and keyframe_idx >= 2:
        history = [keyframe_idx - 2, keyframe_idx - 1, keyframe_idx]
    return history


def extract_future_trajectory(meta, samples, keyframe_idx):
    """提取 keyframe 后 6s 的未来轨迹点（位置 + 速度）。"""
    kf_ts = samples[keyframe_idx]["timestamp"]
    trajectory = []
    # 从 keyframe 的 pose 开始，保证第一个未来点有正确的速度
    kf_ego = _get_ego_pose(meta, samples[keyframe_idx]["token"])
    prev_pose = np.array(kf_ego["translation"][:2]) if kf_ego else None
    prev_ts = kf_ts

    for i in range(keyframe_idx + 1, len(samples)):
        s = samples[i]
        time_diff = (s["timestamp"] - kf_ts) / 1e6
        if time_diff > FUTURE_SECONDS:
            break

        ego = _get_ego_pose(meta, s["token"])
        if ego is None:
            continue

        pos = np.array(ego["translation"][:2])
        velocity = 0.0
        if prev_pose is not None:
            dt = (s["timestamp"] - prev_ts) / 1e6
            if dt > 0:
                velocity = float(np.linalg.norm(pos - prev_pose) / dt)

        trajectory.append({
            "time_offset_s": round(time_diff, 2),
            "position_m": [round(float(pos[0]), 2), round(float(pos[1]), 2)],
            "velocity_m_s": round(velocity, 2),
        })
        prev_pose = pos
        prev_ts = s["timestamp"]

    return trajectory


# ─── Egomotion ───────────────────────────────────────────────────
def compute_frame_egomotion(meta, samples, frame_indices):
    """计算 frame_indices 中每帧相对于前一帧的 egomotion。"""
    frame_set = set(frame_indices)
    egomotions = []
    prev_pose = None

    for i in range(max(frame_indices) + 1):
        ego = _get_ego_pose(meta, samples[i]["token"])
        if ego is None:
            if i in frame_set:
                egomotions.append(None)
            continue

        pos = np.array(ego["translation"][:2])
        rot = Rotation.from_quat(ego["rotation"][1:] + [ego["rotation"][0]])

        if i in frame_set:
            if prev_pose is not None:
                prev_pos, prev_rot = prev_pose
                rel_pos = rot.inv().apply(np.append(pos - prev_pos, 0))[:2]
                rel_yaw = (prev_rot.inv() * rot).as_euler("zyx", degrees=True)[0]
                egomotions.append({
                    "dx_m": round(float(rel_pos[0]), 3),
                    "dy_m": round(float(rel_pos[1]), 3),
                    "dyaw_deg": round(float(rel_yaw), 2),
                })
            else:
                egomotions.append({"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0})

        prev_pose = (pos, rot)

    return egomotions


# ─── 图像加载 ────────────────────────────────────────────────────
def load_keyframe_image(meta, sample_token):
    sd = _find_cam_sd(meta, sample_token)
    if sd:
        return Image.open(NUSCENES_DIR / sd["filename"]).convert("RGB")
    return None


# ─── 视频导出 ────────────────────────────────────────────────────
VIDEO_FPS = 2              # nuScenes keyframe rate
VIDEO_CODEC = "mp4v"       # codec for .mp4


def export_scene_video(meta, scene_name, samples, states, transitions):
    """导出场景前视相机视频，标注决策时刻。"""
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VIDEO_DIR / f"{scene_name}.mp4"

    # 收集所有帧的图像路径
    frame_data = []
    for i, s in enumerate(samples):
        sd = _find_cam_sd(meta, s["token"])
        if sd:
            frame_data.append((i, NUSCENES_DIR / sd["filename"]))

    if not frame_data:
        print(f"  No CAM_FRONT frames found for {scene_name}, skipping video")
        return

    # 读取第一帧获取尺寸
    first_img = cv2.imread(str(frame_data[0][1]))
    if first_img is None:
        print(f"  Failed to read first frame, skipping video")
        return
    h, w = first_img.shape[:2]

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*VIDEO_CODEC), VIDEO_FPS, (w, h))

    # 决策帧集合，用于高亮
    transition_frames = {t[0] for t in transitions}

    for frame_idx, img_path in frame_data:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # 叠加信息文本
        state = states[frame_idx] if frame_idx < len(states) else {}
        speed = state.get("speed", 0)
        accel = state.get("accel", 0)
        info = f"frame {frame_idx}  speed={speed:.1f}m/s  accel={accel:.1f}m/s2"

        cv2.putText(img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

        # 决策时刻标红框
        if frame_idx in transition_frames:
            desc = next(d for fi, d in transitions if fi == frame_idx)
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
            label = f"DECISION: {desc}"
            cv2.putText(img, label, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        writer.write(img)

    writer.release()
    print(f"  Video saved: {out_path} ({len(frame_data)} frames, {len(frame_data) / VIDEO_FPS:.1f}s)")


# ─── Prompt 构建 ─────────────────────────────────────────────────
LONGITUDINAL_OPTIONS = (
    "set_speed_tracking, lead_obstacle_following, speed_adaptation, "
    "gap_searching, acceleration_for_passing, yield, stop_for_static_constraint"
)
LATERAL_OPTIONS = (
    "lane_keeping, merge_split, out_of_lane_nudge, in_lane_nudge, "
    "lane_change, pull_over, turn, lateral_maneuver_abort"
)

SYSTEM_PROMPT = (
    "You are an autonomous driving scene annotator implementing Chain-of-Causation (CoC). "
    "Given a 2-second history of front-camera images, ego-motion data, and future trajectory "
    "around a detected driving decision moment, produce a structured CoC annotation.\n\n"
    "Output ONLY a JSON object with these fields:\n"
    '{\n'
    '  "longitudinal_decision": string,  // one of: ' + LONGITUDINAL_OPTIONS + '\n'
    '  "lateral_decision": string,       // one of: ' + LATERAL_OPTIONS + '\n'
    '  "critical_components": [\n'
    '    {"category": string, "description": string, "frame_index": int}\n'
    '  ],\n'
    '  "coc_trace": string,\n'
    '  "confidence": "high" | "medium" | "low"\n'
    '}\n\n'
    "Rules:\n"
    "- Use ONLY information from the 2s history images (no future information)\n"
    "- The future trajectory is provided for context validation only\n"
    "- critical_components must reference specific objects/signals from the images\n"
    "- frame_index is the 0-based index within the history window where you saw the factor\n"
    "- coc_trace links the causes to the decision in one sentence\n"
    '- confidence: high if clear visual evidence, low if uncertain/occluded\n'
    '- Example coc_trace: "Stop for the red traffic light since it is visible ahead."'
)


def build_messages(meta, scene_name, samples, states, history_idx, transition_desc, future_traj):
    """构建一次决策标注的 chat messages。"""
    user_content = []
    egomotions = compute_frame_egomotion(meta, samples, history_idx)

    # 文本摘要：ego 状态
    lines = [
        f"Scene: {scene_name}",
        f"Decision moment at frame {history_idx[-1]} (2Hz)",
        f"Transition: {transition_desc}",
        "",
        "2s history ego states:",
    ]
    for h_i, idx in enumerate(history_idx):
        emo_str = ""
        if h_i < len(egomotions) and egomotions[h_i]:
            emo = egomotions[h_i]
            emo_str = f", dx={emo['dx_m']:+.2f}m dy={emo['dy_m']:+.2f}m dyaw={emo['dyaw_deg']:+.1f}°"
        lines.append(
            f"  frame {h_i}: speed={states[idx]['speed']:.1f}m/s "
            f"accel={states[idx]['accel']:.1f}m/s²{emo_str}"
        )

    # 未来轨迹摘要
    if future_traj:
        lines.append("")
        lines.append("Future trajectory (6s, for context validation only):")
        # 只输出关键时间点，不全输出
        for t in [0.5, 1.0, 2.0, 4.0, 6.0]:
            closest = min(future_traj, key=lambda p: abs(p["time_offset_s"] - t))
            if abs(closest["time_offset_s"] - t) < 1.0:
                lines.append(
                    f"  t={closest['time_offset_s']:.1f}s: "
                    f"velocity={closest['velocity_m_s']:.1f}m/s"
                )

    user_content.append({"type": "text", "text": "\n".join(lines)})

    # 历史图像（单前视相机）
    for h_i, idx in enumerate(history_idx):
        dt_s = idx * 0.5
        user_content.append({
            "type": "text",
            "text": f"\n--- History frame {h_i} (frame {idx}, t={dt_s:.1f}s, speed={states[idx]['speed']:.1f}m/s) ---",
        })
        img = load_keyframe_image(meta, samples[idx]["token"])
        if img is not None:
            img.thumbnail((640, 360), Image.LANCZOS)
            user_content.append({"type": "image", "image": img})

    user_content.append({
        "type": "text",
        "text": (
            "\nAnnotate this driving decision. "
            "Identify what you see in the images (other vehicles, traffic lights, pedestrians, road markings) "
            "and determine the longitudinal and lateral driving decisions. "
            "Output JSON object only."
        ),
    })

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ─── 推理 ────────────────────────────────────────────────────────
def generate(messages):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    image_inputs, video_inputs, _ = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )

    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs

    sampling_params = SamplingParams(temperature=0.3, max_tokens=MAX_NEW_TOKENS)
    inputs = [{"prompt": text, "multi_modal_data": mm_data}]
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    return outputs[0].outputs[0].text


def parse_response(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    return None


# ─── 主流程 ──────────────────────────────────────────────────────
def annotate_scene(meta, scene_name):
    print(f"\n{'='*60}")
    print(f"Annotating {scene_name}...")

    samples = get_scene_keyframes(meta, scene_name)
    states = compute_ego_states(meta, samples)
    transitions = detect_decision_moments(states)

    print(f"  {len(samples)} keyframes, {len(transitions)} decision moments detected")
    for i, desc in transitions:
        print(f"    frame {i}: {desc} (speed={states[i]['speed']:.1f}m/s)")

    # 导出场景视频
    export_scene_video(meta, scene_name, samples, states, transitions)

    if not transitions:
        print("  No decision moments detected, skipping")
        return {"scene_name": scene_name, "num_keyframes": len(samples), "events": []}

    events = []
    for kf_idx, desc in transitions:
        history_idx = extract_history(meta, samples, kf_idx)
        future_traj = extract_future_trajectory(meta, samples, kf_idx)
        print(f"\n  Decision at frame {kf_idx} ({desc}), "
              f"{len(history_idx)} history frames, {len(future_traj)} future points")

        try:
            messages = build_messages(
                meta, scene_name, samples, states, history_idx, desc, future_traj
            )
            response_text = generate(messages)
            print(f"    Response: {response_text[:150]}")

            parsed = parse_response(response_text)
            if parsed:
                events.append({
                    "frame": kf_idx,
                    "timestamp_us": int(samples[kf_idx]["timestamp"]),
                    "transition": desc,
                    "future_trajectory": future_traj,
                    **parsed,
                })
                print(f"    OK: {parsed.get('longitudinal_decision', '?')} / "
                      f"{parsed.get('lateral_decision', '?')} "
                      f"[{parsed.get('confidence', '?')}]")
            else:
                print("    Failed to parse response")
                events.append({
                    "frame": kf_idx,
                    "timestamp_us": int(samples[kf_idx]["timestamp"]),
                    "transition": desc,
                    "future_trajectory": future_traj,
                    "error": "parse_failed",
                    "raw_response": response_text[:500],
                })
        except Exception as e:
            traceback.print_exc()
            events.append({
                "frame": kf_idx,
                "timestamp_us": int(samples[kf_idx]["timestamp"]),
                "transition": desc,
                "error": str(e),
            })

    return {"scene_name": scene_name, "num_keyframes": len(samples), "events": events}


def export_video_only(meta, scene_name):
    """仅导出视频，不加载模型。"""
    samples = get_scene_keyframes(meta, scene_name)
    states = compute_ego_states(meta, samples)
    transitions = detect_decision_moments(states)
    print(f"  {len(samples)} keyframes, {len(transitions)} decision moments")
    export_scene_video(meta, scene_name, samples, states, transitions)


if __name__ == "__main__":
    video_only = "--video-only" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--video-only"]

    meta = load_nuscenes_meta()
    scene_names = [s["name"] for s in meta["scene"]]
    print(f"Found {len(scene_names)} scenes: {scene_names}")

    if args:
        scene_names = [args[0]]

    if video_only:
        # 仅导出视频，不需要模型
        for name in scene_names:
            try:
                export_video_only(meta, name)
            except Exception as e:
                traceback.print_exc()
        print(f"\nVideos saved to {VIDEO_DIR}/")
    else:
        load_model()
        results = {}
        for name in scene_names:
            try:
                results[name] = annotate_scene(meta, name)
            except Exception as e:
                traceback.print_exc()
                results[name] = {"scene_name": name, "events": [], "error": str(e)}

        with open(OUTPUT_FILE, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved to {OUTPUT_FILE}")
