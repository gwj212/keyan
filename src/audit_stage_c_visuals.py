from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from full_gaussian_completion_v1 import UnifiedFullGaussianModel
import train_adapointr_vggt_gaussian_bridge as legacy
import train_full_gaussian_completion_v1 as train


out = Path("outputs/full_gaussian_completion_overfit40_v1")
audit = out / "gate_audit_v1"
audit.mkdir(exist_ok=True)
cases = torch.load(out / "prepared_cases.pt", map_location="cpu")
wanted = {
    "1-11067-50296",
    "1-13713-91852",
    "1-11927-41454",
    "1-14806-1947",
}
device = torch.device("cuda:0")
model = UnifiedFullGaussianModel(
    query_count=512, hidden_dim=160, heads=8, depth=4
).to(device)
model.load_state_dict(torch.load(out / "last.pt", map_location="cpu")["model"])
model.eval()
rows = []

for raw in cases:
    if raw["scene"] not in wanted:
        continue
    case = train.move_case(raw, device)
    with torch.no_grad():
        prediction = model(case["visible"], case["evidence"], hard_split=True)
    visible_count = int(prediction["visible_count"])
    keys = ("xyz", "scale", "rotation", "opacity", "color")
    baseline = {key: case["visible"][key][0] for key in keys}
    candidate = {key: prediction[key][0] for key in keys}
    completion = {key: prediction[key][0, visible_count:] for key in keys}
    hidden = case["hidden_xyz"][0]
    visible_coverage = torch.cdist(
        case["visible"]["xyz"][0].float(), hidden.float()
    ).amin(0).mean()
    active = prediction["opacity"][0, visible_count:, 0] > 1e-5
    completion_coverage = torch.cdist(
        prediction["xyz"][0, visible_count:][active].float(), hidden.float()
    ).amin(0).mean()
    print(
        case["scene"], "K", case["K"],
        "visible_only_coverage", float(visible_coverage),
        "completion_coverage", float(completion_coverage),
        "active", int(active.sum()),
    )

    render_hw = train.proportional_hw(case["source_hw"], 192)
    intrinsics = legacy.scale_intrinsics(
        case["target_intrinsics"], render_hw, source_hw=case["source_hw"]
    )
    bottom = case["target_extrinsics"].new_tensor([[0.0, 0.0, 0.0, 1.0]])
    slot = 0
    target = F.interpolate(
        case["target_gt"][slot : slot + 1], render_hw,
        mode="bilinear", align_corners=False, antialias=True,
    )[0]
    baseline_rgb, _ = legacy.rasterize(
        baseline, case["target_extrinsics"][slot], intrinsics[slot], bottom,
        render_hw,
    )
    candidate_rgb, _ = legacy.rasterize(
        candidate, case["target_extrinsics"][slot], intrinsics[slot], bottom,
        render_hw,
    )
    completion_rgb, completion_alpha = legacy.rasterize(
        completion, case["target_extrinsics"][slot], intrinsics[slot], bottom,
        render_hw,
    )
    images = []
    for value in (target, baseline_rgb, candidate_rgb, completion_rgb):
        array = (
            value.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
        ).astype(np.uint8)
        images.append(Image.fromarray(array))
    alpha = (completion_alpha.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    images.append(Image.fromarray(alpha).convert("RGB"))
    canvas = Image.new(
        "RGB", (sum(image.width for image in images), images[0].height + 28),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    left = 0
    for label, image in zip(
        ("GT", "visible", "full", "completion", "comp alpha"), images
    ):
        canvas.paste(image, (left, 28))
        draw.text((left + 4, 6), label, fill="black")
        left += image.width
    filename = "K%d_%s.png" % (case["K"], case["scene"])
    canvas.save(audit / filename)
    rows.append((case["K"], case["scene"], canvas))

rows.sort()
width = max(row[2].width for row in rows)
height = sum(row[2].height + 24 for row in rows)
montage = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(montage)
top = 0
for k_value, scene, image in rows:
    draw.text((4, top + 4), "K%d %s" % (k_value, scene), fill="black")
    top += 24
    montage.paste(image, (0, top))
    top += image.height
montage.save(audit / "worst_by_k_montage.png")
print(audit / "worst_by_k_montage.png")
