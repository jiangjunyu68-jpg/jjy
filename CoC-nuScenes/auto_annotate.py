"""Auto-annotate nuScenes scenes with CoC events using local Qwen3 VL model."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration

# ─── 配置 ───────────────────────────────────────────────────────
NUSCENES_DIR = Path(__file__).resolve().parent.parent / "nuScenes-mini" / "v1.0-mini"
OUTPUT_FILE = Path(__file__).resolve().parent / "coc_events.json"

MODEL_ID = "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"

MAX_IMAGES_PER_SCENE = 8
MAX_NEW_TOKENS = 1024

# ─── 模型加载 ────────────────────────────────────────────────────
processor = None
model = None


def load_model():
    global processor, model
    print(f"Loading model {MODEL_ID} ...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded on {model.device}")


# ─── 数据加载 ────────────────────────────────────────────────────
def load_nuscenes_meta():
    meta = {}
    for name in ("scene", "sample", "sample_data", "ego_pose"):
        with open(NUSCENES_DIR / f"{name}.json") as f:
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


def compute_speeds(meta, samples):
    speeds = []
    prev_pos = None
    prev_ts = None
    for s in samples:
        ego = None
        for sd in meta["sample_data"]:
            if sd.get("sample_token") == s["token"] and sd["is_key_frame"]:
                if "CAM_FRONT" in sd.get("filename", ""):
                    ego = meta["ep_by_token"].get(sd["ego_pose_token"])
                    break
        if ego is None:
            speeds.append(0.0)
            continue
        pos = np.array(ego["translation"][:2])
        ts = s["timestamp"]
        if prev_pos is not None and prev_ts is not None:
            dt = (ts - prev_ts) / 1e6
            speed = float(np.linalg.norm(pos - prev_pos) / dt) if dt > 0 else 0.0
        else:
            speed = 0.0
        speeds.append(speed)
        prev_pos = pos
        prev_ts = ts
    return speeds


def load_keyframe_image(meta, sample_token, camera="CAM_FRONT"):
    for sd in meta["sample_data"]:
        if sd.get("sample_token") == sample_token and sd["is_key_frame"]:
            if camera in sd.get("filename", ""):
                return Image.open(NUSCENES_DIR / sd["filename"]).convert("RGB")
    return None


def select_keyframes(n, max_n=MAX_IMAGES_PER_SCENE):
    if n <= max_n:
        return list(range(n))
    return np.linspace(0, n - 1, max_n, dtype=int).tolist()


# ─── Prompt 构建 ─────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an autonomous driving scene annotator. "
    "Given front-camera images and ego vehicle speed data from a driving scene, "
    "identify key driving events.\n\n"
    "Output ONLY a JSON array. Each element:\n"
    '- "event_start_frame": int (0-based frame index)\n'
    '- "event_start_timestamp_us": int (frame_index * 500000 for 2Hz)\n'
    '- "cot": string (one sentence of causal reasoning)\n\n'
    "Focus on: deceleration for lead vehicle, stopping at traffic light/sign, "
    "yielding to pedestrians, lane changes, acceleration after stop."
)


def build_messages(meta, scene_name, samples, speeds, selected):
    """构建 chat messages，格式与 processor.apply_chat_template 兼容。"""
    # 用户内容
    user_content = []

    # 文本摘要
    lines = [f"Scene: {scene_name}", f"Total keyframes: {len(samples)} (2Hz)", "", "Ego speed at sampled frames:"]
    for i in selected:
        lines.append(f"  frame {i}: {speeds[i]:.1f} m/s")
    user_content.append({"type": "text", "text": "\n".join(lines)})

    # 图像
    for i in selected:
        img = load_keyframe_image(meta, samples[i]["token"])
        if img is not None:
            img.thumbnail((640, 360), Image.LANCZOS)
            dt_s = i * 0.5
            user_content.append({
                "type": "text",
                "text": f"\nFrame {i} (t={dt_s:.1f}s, speed={speeds[i]:.1f}m/s):",
            })
            user_content.append({"type": "image", "image": img})

    user_content.append({
        "type": "text",
        "text": "\nAnnotate the key driving events. Output JSON array only.",
    })

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return messages


# ─── 推理 ────────────────────────────────────────────────────────
def generate(messages):
    """用本地模型生成回复。"""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # 提取图像
    images = []
    for msg in messages:
        for item in msg["content"]:
            if item.get("type") == "image" and "image" in item:
                images.append(item["image"])

    inputs = processor(text=[text], images=images if images else None, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, temperature=0.3, do_sample=True)

    # 只取生成部分
    generated = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(generated, skip_special_tokens=True)


def parse_response(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    start = text.find("[")
    end = text.rfind("]") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    return []


# ─── 主流程 ──────────────────────────────────────────────────────
def annotate_scene(meta, scene_name):
    print(f"\n{'='*60}")
    print(f"Annotating {scene_name}...")

    samples = get_scene_keyframes(meta, scene_name)
    speeds = compute_speeds(meta, samples)
    selected = select_keyframes(len(samples))

    print(f"  {len(samples)} keyframes, sampling {len(selected)} frames")

    messages = build_messages(meta, scene_name, samples, speeds, selected)

    print("  Generating...")
    response_text = generate(messages)
    print(f"  Response: {response_text[:200]}")

    events = parse_response(response_text)
    print(f"  Parsed {len(events)} events")

    return {
        "scene_name": scene_name,
        "num_keyframes": len(samples),
        "events": events,
    }


if __name__ == "__main__":
    load_model()
    meta = load_nuscenes_meta()

    scene_names = [s["name"] for s in meta["scene"]]
    print(f"Found {len(scene_names)} scenes: {scene_names}")

    if len(sys.argv) > 1:
        scene_names = [sys.argv[1]]

    results = {}
    for name in scene_names:
        try:
            results[name] = annotate_scene(meta, name)
        except Exception as e:
            print(f"  ERROR: {e}")
            results[name] = {"scene_name": name, "events": [], "error": str(e)}

    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_FILE}")
