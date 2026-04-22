#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_ROOT="$SCRIPT_DIR/run_alpamayo15"

SCENE_IDS=(
	"clipgt-01d503d4-449b-46fc-8d78-9085e70d3554"
	"clipgt-02eadd92-02f1-46d8-86fe-a9e338fed0b6"
	"clipgt-060131e7-ee72-477c-89da-083e0b446566"
	"clipgt-05bb8212-63e1-40a8-b4fc-3142c0e94646"
	"clipgt-07981e6a-22dd-4796-ad2f-1252037ecd28"
	"clipgt-0e002edd-c307-437c-9b97-6a1f6d28ac91"
)

mkdir -p "$LOG_ROOT"

for scene_id in "${SCENE_IDS[@]}"; do

	echo "[INFO] Running scene: $scene_id"
	uv run alpasim_wizard \
		deploy=local \
		topology=1gpu \
		driver=alpamayo1_5 \
		"wizard.log_dir=$LOG_ROOT" \
		"defines.drivers=$WORKSPACE_DIR" \
		driver.model.checkpoint_path=/mnt/drivers/Alpamayo-1.5-10B \
		"services.driver.environments=[\"HF_HUB_OFFLINE=1\",\"TRANSFORMERS_OFFLINE=1\",\"MPLCONFIGDIR=/tmp/matplotlib\"]" \
		"eval.video.video_layouts=[DEFAULT,REASONING_OVERLAY]" \
		"scenes.scene_ids=['$scene_id']"
done

echo "[INFO] All scenes completed."
